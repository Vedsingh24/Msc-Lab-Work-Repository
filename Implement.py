import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor as MLP

df = pd.read_csv("data_gaussian_practice.csv")
print(df.info())
print(df["u"].cov(df["y"]))
print(df["u"].shift(1).corr(df["y"]))

# plt.plot(df["time_s"],df["u"],label = "input")
# plt.plot(df["time_s"],df["y"],label = 'output')
# plt.xlabel("Time(s)")
# plt.ylabel("Ip/Op")
# plt.legend()
# plt.grid()


#Splitting the dataset into training and testing
split = int(0.7*len(df))
train = df[:split]
test = df[split:]
u_train = train["u"]
y_train = train["y"]
u_test = test["u"]
y_test = test["y"]


#function for creating delayed dataset
def delayed_dataset(u,y,delay):
    u = np.array(u)
    y = np.array(y)
    X=[]
    Y=[]
    
    for i in range(len(u)-delay-1): #Ensuring sliding window still fits (-1 for index 0, delay to ensure everything fits)
        X.append(u[i:i+delay])
        Y.append(y[i+delay+1])
       
    return np.array(X),np.array(Y)
#Delayed dataset creation for training
X,Y = delayed_dataset(u_train,y_train,50)
X1,Y1 = delayed_dataset(u_test,y_test,50)
#Creating a model 
model = MLP(hidden_layer_sizes = (50,10),
activation = "relu",
solver = 'adam',
batch_size = 1,
max_iter =30,
random_state =42,
verbose = True
)

#Training the dataset
model.fit(X,Y)
tuned_model = model
ypred_train =  tuned_model.predict(X)
ypred_test = tuned_model.predict(X1)

#calculating mean squared error
train_mse = np.mean((ypred_train - Y)**2)
test_mse = np.mean((ypred_test - Y1)**2)

print(f"The training and testing mean squared errors for the model are {train_mse} and {test_mse} respectively")

#plotting the predcited and the actual testing output
plt.plot(ypred_train,label = "prediction")
plt.plot(Y,label = "Actual")
plt.title("Training Actual v/s Pred")
plt.legend()
plt.grid()
plt.show()