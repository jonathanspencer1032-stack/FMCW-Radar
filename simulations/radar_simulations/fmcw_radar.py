from scipy import signal as si
import numpy as np
import matplotlib.pyplot as plt

fs = 44000 #samples / second
t_end = 1 #seconds
c=3*10**8

t = np.linspace(0, 1, (t_end* fs)) #array of 1 second samples

#create chirp
f0=220
f1=2.44*10**9
fmcw_signal = si.chirp(t,f0=f0, f1=f1, t1=t_end/4, method='linear')

#approximate reflected signal
def radar_bounce(distance : int): #distance in meters

    delay = (2*distance)/(c) #time delay for signal



#mix tx and rx signal

#fourier transform

#range transmform