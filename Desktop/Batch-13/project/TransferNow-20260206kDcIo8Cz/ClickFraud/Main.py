
#=================flask code starts here
from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory
import pandas as pd #pandas to read and explore dataset
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import RFE
from sklearn.naive_bayes import GaussianNB
from keras.layers import  MaxPooling2D
from keras.layers import Convolution2D
from keras.layers import Dense, Dropout, Activation, Flatten, LSTM, RepeatVector, GRU
from keras.utils.np_utils import to_categorical
from keras.models import Sequential, load_model, Model
import pickle
from keras.callbacks import ModelCheckpoint
import os
from sklearn.ensemble import RandomForestClassifier
from attention import attention

app = Flask(__name__)
app.secret_key = 'welcome'

dataset = pd.read_csv("Dataset/click_fraud_dataset.csv")
labels = ['Human Clicked', 'Bot Clicked']
#dataset processing like non-numeric data encoding to numeric values and then replace missing values with mean
label_encoder = []
columns = dataset.columns
types = dataset.dtypes.values
for j in range(len(types)):#loop and check each column for non-numeric values
    name = types[j]
    if name == 'object': #finding column with object type
        le = LabelEncoder()
        dataset[columns[j]] = pd.Series(le.fit_transform(dataset[columns[j]].astype(str)))#encode all str columns to numeric
        label_encoder.append([columns[j], le])
dataset.fillna(dataset.mean(), inplace = True)#replace missing values with 0
Y = dataset['is_fraudulent'].ravel()#extract best parser column as the target class value
Y = Y.astype('int')
dataset.drop(['is_fraudulent'], axis = 1,inplace=True)#remove irrelevant columns
X = dataset.values
selector = RFE(estimator=RandomForestClassifier(), n_features_to_select=16, step=1)
selector.fit(X, Y) #applying RFE features selection
X = selector.transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
data = np.load("model/data.npy", allow_pickle=True)
X_train, X_test, y_train, y_test = data
X_train1 = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1, 1))
X_test1 = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1, 1))
y_train1 = to_categorical(y_train)
y_test1 = to_categorical(y_test)
def getModel():
    #defining CNN layer
    global X_train1, X_test1, y_train1, y_test1
    ext_model = Sequential()
    ext_model.add(Convolution2D(32, (1, 1), input_shape = (X_train1.shape[1], X_train1.shape[2], X_train1.shape[3]), activation = 'relu'))
    ext_model.add(MaxPooling2D(pool_size = (1, 1)))
    ext_model.add(Convolution2D(32, (1, 1), activation = 'relu'))
    ext_model.add(MaxPooling2D(pool_size = (1, 1)))
    ext_model.add(Flatten())
    ext_model.add(RepeatVector(3))
    ext_model.add(attention(return_sequences=True,name='attention')) # ========define Attention layer
    ext_model.add(Flatten())
    ext_model.add(Dense(units = 256, activation = 'relu'))
    ext_model.add(Dense(units = y_train1.shape[1], activation = 'softmax'))
    ext_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
    ext_model.load_weights("model/extension_weights.hdf5")
    return ext_model

@app.route('/Predict', methods=['GET', 'POST'])
def predictView():
    return render_template('Predict.html', msg='')

@app.route('/index', methods=['GET', 'POST'])
def index():
    return render_template('index.html', msg='')

@app.route('/UserLogin', methods=['GET', 'POST'])
def UserLogin():
    return render_template('UserLogin.html', msg='')

@app.route('/UserLoginAction', methods=['GET', 'POST'])
def UserLoginAction():
    if request.method == 'POST' and 't1' in request.form and 't2' in request.form:
        user = request.form['t1']
        password = request.form['t2']
        if user == "admin" and password == "admin":
            return render_template('UserScreen.html', msg="<font size=3 color=blue>Welcome "+user+"</font>")
        else:
            return render_template('UserLogin.html', msg="<font size=3 color=red>Invalid login details</font>")

@app.route('/Logout')
def Logout():
    return render_template('index.html', msg='')

@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():
    if request.method == 'POST':
        global selector, labels
        ext_model = getModel()
        testData = pd.read_csv("Dataset/testData.csv")#load test data
        data = testData.values
        for i in range(len(label_encoder)-1):#label encoding from non-numeric to numeric
            le = label_encoder[i]
            testData[le[0]] = pd.Series(le[1].transform(testData[le[0]].astype(str)))#encode all str columns to numeric
        testData.fillna(dataset.mean(), inplace = True)#replace misisng values with mean    
        testData = testData.values    
        testData = selector.transform(testData) #RFE to select features
        testData = np.reshape(testData, (testData.shape[0], testData.shape[1], 1, 1))
        predict = ext_model.predict(testData)#apply extension model to predict fraud type
        predict = np.argmax(predict, axis=1)
        output = '<table border=1 align=center width=100%><tr>'
        output += '<th><font size="3" color="black">Test Data</font></th>'
        output += '<th><font size="3" color="blue">Predicted Clicked Type</font></th></tr>'
        for i in range(len(predict)):
            output += "<tr>"
            output += '<td><font size="3" color="black">'+str(data[i])+'</font></td>'
            if predict[i] == 0:
                output += '<td><font size="4" color="green">'+labels[predict[i]]+'</font></td>'
            else:
                output += '<td><font size="4" color="red">'+labels[predict[i]]+'</font></td>' 
        output += "</table><br/><br/><br/><br/>"             
        return render_template('UserScreen.html', msg=output)

if __name__ == '__main__':
    app.run()    
