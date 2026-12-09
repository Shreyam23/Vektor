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
import numpy as np
class linear_regression:
    def __init__(self,learning_rate=0.05,iterations=1500,normalize=False):
        self.learning_rate=learning_rate
        self.iterations=iterations
        self.normalize=normalize
        self.w=None
        self.b=0.0
        self.mu=None
        self.sigma=None
        self.cost_history=[]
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
            predictions =np.dot(x,self.w)+self.b
            errors=predictions-y
            cost=np.sum(errors**2)/(2*m)
            self.cost_history.append(cost)
            der_w=np.dot(x.T,errors)/m
            der_b=np.sum(errors)/m
            self.w= self.w-self.learning_rate*der_w
            self.b= self.b-self.learning_rate*der_b
    def predict(self,x):
        x=np.array(x,dtype=float)
        if x.ndim==0:
           x=x.reshape(1,1)
        elif x.ndim==1:
            x=x.reshape(-1,1) if len(self.w)==1 else x.reshape(1,-1)
        if self.normalize:
            x=(x-self.mu)/(self.sigma+1e-8)
        return np.dot(x,self.w)+self.b
            
        
