import numpy as np
class logistic_regression:
    def __init__(self,learning_rate=0.1,iterations=2000,lam=0.0,normalize=False):
       self.learning_rate=learning_rate
       self.iterations=iterations
       self.lam=lam
       self.normalize=normalize
       self.w=None
       self.b=0.0
       self.mu=None
       self.sigma=None
       self.cost_history=[]
    def sigmoid(self,z):
     z=np.clip(z,-500,500)
     return 1/(1+np.exp(-z))
    def compute_cost(self,x,y):
        m=x.shape[0]
        z=np.dot(x,self.w)+self.b
        y_hat=self.sigmoid(z)
        # prevent log(0) from infinity crash
        eps=1e-15
        y_hat=np.clip(y_hat,eps,1-eps)
        cost=-np.sum(y*np.log(y_hat)+(1-y)*np.log(1-y_hat))/m
        return cost
    def compute_cost_reg(self,x,y):
        m=x.shape[0]
        base_cost=self.compute_cost(x,y)
        reg_cost=self.lam/(2*m)*np.sum(self.w**2)
        return reg_cost+base_cost    
    def fit(self,x,y):
      x=np.array(x,dtype=float)
      y=np.array(y,dtype=float)
      if x.ndim==1:
            x=x.reshape(-1,1)
      if self.normalize:
        self.mu=np.mean(x,axis=0)
        self.sigma=np.std(x,axis=0)
        x=(x-self.mu)/(self.sigma+1e-8)
      m,n=x.shape
      self.w=np.zeros(n)
      self.b=0.0
      self.cost_history=[]
      for i in range(self.iterations):
         y_hat=self.sigmoid(np.dot(x,self.w)+self.b)
         errors=y_hat-y
         cost=self.compute_cost_reg(x,y)
         self.cost_history.append(cost)
         der_w=(np.dot(x.T,errors)/m)+(self.lam/m)*self.w
         der_b=np.sum(errors)/m
         self.w=self.w-self.learning_rate*der_w
         self.b=self.b-self.learning_rate*der_b
    def predict_proba(self,x):
       x=np.array(x,dtype=float)
       if x.ndim==0:
          x=x.reshape(1,1)
       elif x.ndim==1:
         x=x.reshape(-1,1) if len(self.w)==1 else x.reshape(1,-1)
       if self.normalize:
          x=(x-self.mu)/(self.sigma+1e-8)
       return self.sigmoid(np.dot(x,self.w)+self.b)
    def predict(self,x,threshold=0.5):
       probs=self.predict_proba(x)
       return(probs>=threshold).astype(int)

        


       