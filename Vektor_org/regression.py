import numpy as np
class linear_regression:
    def __init__(self,learning_rate=0.05,iterations=1500):
        self.learning_rate=learning_rate
        self.iterations=iterations
        self.w=0.0
        self.b=0.0
        self.cost_history=[]
    def fit(self,x,y):
        m=len(x)
        for i in range(self.iterations):
            predictions=self.w*x+self.b
            errors=predictions-y
            cost=np.sum(errors**2)/(2*m)
            self.cost_history.append(cost)
            der_w=np.sum(errors*x)/m
            der_b=np.sum(errors)/m
            w_new=self.w-self.learning_rate*der_w
            b_new=self.b-self.learning_rate*der_b
            self.w=w_new
            self.b=b_new
    def predict(self,x):
        return self.w*x+self.b

            
        
