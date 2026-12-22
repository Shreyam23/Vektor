import numpy as np


class neural_network:
    def __init__(
        self,
        hidden_layers=(64, 32),
        activation="relu",
        learning_rate=0.2,
        iterations=1000,
        lam=0.1,
        normalize=True,
        random_state=42,
    ):
        self.hidden_layers = list(hidden_layers)
        self.activation = activation.lower()
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.lam = lam
        self.normalize = normalize
        self.random_state = random_state

        self.weights = []
        self.biases = []
        self.mu = None
        self.sigma = None
        self.classes_ = None
        self.output_mode = None
        self.cost_history = []

    def _sigmoid(self, Z):
        Z = np.clip(Z, -500, 500)
        return 1.0 / (1.0 + np.exp(-Z))

    def _relu(self, Z):
        return np.maximum(0.0, Z)

    def _softmax(self, Z):
        Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_Z = np.exp(Z_shifted)
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def _activate(self, Z):
        if self.activation == "relu":
            return self._relu(Z)
        elif self.activation == "sigmoid":
            return self._sigmoid(Z)
        else:
            raise ValueError("Unsupported activation. Choose 'relu' or 'sigmoid'.")

    def _activate_derivative(self, Z):
        if self.activation == "relu":
            return (Z > 0.0).astype(float)
        else:
            s = self._sigmoid(Z)
            return s * (1.0 - s)

    def _init_parameters(self, layer_sizes):
        rng = np.random.default_rng(self.random_state)
        self.weights = []
        self.biases = []

        for i in range(len(layer_sizes) - 1):
            n_in = layer_sizes[i]
            n_out = layer_sizes[i + 1]
            W = rng.standard_normal((n_in, n_out)) * 0.1
            b = np.zeros((1, n_out))
            self.weights.append(W)
            self.biases.append(b)

    def _prepare_targets(self, y):
        y = np.array(y)
        self.classes_ = np.unique(y)
        m = len(y)
        num_classes = len(self.classes_)

        label_to_idx = {}
        for idx in range(num_classes):
            label_to_idx[self.classes_[idx]] = idx

        y_idx = np.zeros(m, dtype=int)
        for i in range(m):
            y_idx[i] = label_to_idx[y[i]]

        if num_classes == 2:
            self.output_mode = "sigmoid"
            return y_idx.astype(float).reshape(-1, 1)

        self.output_mode = "softmax"
        Y_onehot = np.zeros((m, num_classes), dtype=float)
        for i in range(m):
            Y_onehot[i, y_idx[i]] = 1.0
        return Y_onehot

    def _forward(self, X):
        activations = [X]
        z_values = []
        num_layers = len(self.weights)

        for i in range(num_layers):
            Z = np.dot(activations[i], self.weights[i]) + self.biases[i]
            z_values.append(Z)

            if i < num_layers - 1:
                A = self._activate(Z)
            else:
                if self.output_mode == "softmax":
                    A = self._softmax(Z)
                else:
                    A = self._sigmoid(Z)

            activations.append(A)

        return activations, z_values

    def _compute_cost(self, A_out, Y):
        m = Y.shape[0]
        eps = 1e-15
        A_safe = np.clip(A_out, eps, 1.0 - eps)

        if self.output_mode == "softmax":
            base_cost = -np.sum(Y * np.log(A_safe)) / m
        else:
            base_cost = -np.sum(Y * np.log(A_safe) + (1.0 - Y) * np.log(1.0 - A_safe)) / m

        reg_sum = 0.0
        for i in range(len(self.weights)):
            reg_sum = reg_sum + np.sum(self.weights[i] ** 2)
        reg_cost = (self.lam / (2.0 * m)) * reg_sum

        return base_cost + reg_cost

    def _backward(self, activations, z_values, Y):
        m = Y.shape[0]
        num_layers = len(self.weights)
        dW_list = [None] * num_layers
        db_list = [None] * num_layers

        dZ = activations[-1] - Y

        for i in range(num_layers - 1, -1, -1):
            A_prev = activations[i]
            dW_list[i] = (np.dot(A_prev.T, dZ) / m) + (self.lam / m) * self.weights[i]
            db_list[i] = np.sum(dZ, axis=0, keepdims=True) / m

            if i > 0:
                dA_prev = np.dot(dZ, self.weights[i].T)
                dZ = dA_prev * self._activate_derivative(z_values[i - 1])

        return dW_list, db_list

    def fit(self, X, y, verbose=False):
        X = np.array(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if self.normalize:
            self.mu = np.mean(X, axis=0)
            self.sigma = np.std(X, axis=0)
            X = (X - self.mu) / (self.sigma + 1e-8)

        Y = self._prepare_targets(y)
        n_features = X.shape[1]
        n_outputs = Y.shape[1]

        layer_sizes = [n_features] + self.hidden_layers + [n_outputs]
        self._init_parameters(layer_sizes)
        self.cost_history = []

        for step in range(self.iterations):
            activations, z_values = self._forward(X)
            cost = self._compute_cost(activations[-1], Y)
            self.cost_history.append(cost)

            dW_list, db_list = self._backward(activations, z_values, Y)

            for i in range(len(self.weights)):
                self.weights[i] = self.weights[i] - self.learning_rate * dW_list[i]
                self.biases[i] = self.biases[i] - self.learning_rate * db_list[i]

            if verbose and step % 100 == 0:
                print(f"Iteration {step}/{self.iterations} - Cost: {cost:.4f}")

        return self

    def predict_proba(self, X):
        X = np.array(X, dtype=float)
        n_features = self.weights[0].shape[0]
        if X.ndim == 1:
            if n_features == 1:
                X = X.reshape(-1, 1)
            else:
                X = X.reshape(1, -1)

        if self.normalize:
            X = (X - self.mu) / (self.sigma + 1e-8)

        activations, _ = self._forward(X)
        return activations[-1]

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)
        if self.output_mode == "sigmoid":
            idx = (probs.ravel() >= threshold).astype(int)
            return self.classes_[idx]
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]