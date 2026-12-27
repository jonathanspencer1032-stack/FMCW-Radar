from scipy import signal as si
from scipy import fft 
import numpy as np
import matplotlib.pyplot as plt

fs_rf = 200*(10**6) #samples / second
t_end = 0.015 #seconds
t_chirp = 0.010 #seconds
num_samples = int(np.floor(t_end* fs_rf)) # num samples in simulation

c=3*10**8 #speed of light m/s
bandw = 50*(10**6) #bandwidth in Hz
chirp_slope = bandw / t_chirp #chirp slope

t_v = np.linspace(0, t_end, num_samples) #array of 1 second samples

target_distances = [10, 20, 30, 40, 50, 60, 70, 80] #meters 

#receiver noise
noise_figure_db = 10 #receiver noise figure in dB, raise this for a noisier receiver
temperature = 290 #kelvin
k_b = 1.380649e-23 #boltzmann constant J/K
rng = np.random.default_rng(0) #fixed seed so runs are repeatable, remove the 0 for new noise each run

#peak detection
max_range = 100 #meters, ignore anything past this
detection_threshold_db = 15 #how far above the noise floor a peak has to be

#create chirp, assume baseband
f0=0 #hz
f1=f0+bandw #hz
tx_v = si.chirp(t_v,f0=f0, f1=f1, t1=t_chirp, method='linear') #create one linear chirp


#approximate reflected signal time delay
def distance_time_delay(distance : int): #distance in meters

    delay = (2*distance)/(c) #time delay for signal
    return delay

#time delay to sample delay
def time_delay_to_sample_delay(time_delay : float): #time in seconds

    sample_delay = int(np.floor(fs_rf * time_delay))
    return sample_delay

#radar equation calculation to get received power
def rx_power(distance, wavelength = 1, tx_pwr=1, gain = 1, rcs=1, loss = 1):
    rx_pwr = (tx_pwr*gain*(wavelength**2)*rcs)/(((4*np.pi)**3)*(distance**4)*loss)
    return rx_pwr

#gen rx vector
def receive_signal_vector():
    global rx_v

    rx_v = np.zeros(num_samples)
    #go through each distance and calculate the reflected signal from the signal at that distance
    for distance in target_distances:
        time_delay = distance_time_delay(distance)
        sample_delay = time_delay_to_sample_delay(time_delay)
        rx_p = rx_power(distance)
        rx_v += np.sqrt(rx_p) * np.roll(tx_v, sample_delay) #sqrt because dealing with amplitude not power.

    return rx_v

rx_v = receive_signal_vector()

#add thermal noise, power = kTB * noise figure. real samples cover a bandwidth of fs/2
noise_pwr = k_b * temperature * (fs_rf/2) * 10**(noise_figure_db/10)
rx_v += rng.normal(0, np.sqrt(noise_pwr), num_samples)

#mix tx and rx signal to get intermediate freqeuency vector
if_v = tx_v * rx_v

#fourier transform
if_fv = fft.fft(if_v * si.windows.hann(num_samples)) #windowing helps with spectral leakage.

#plot frequency spectrum 
#plot frequency spectrum
N = len(if_v)
freqs = fft.fftfreq(N, d=1/fs_rf)[:N//2]             #Hz, positive half only
mag_db = 20*np.log10(np.abs(if_fv[:N//2]) + 1e-20)   #offset avoids log(0)
ranges = freqs * c / (2*chirp_slope)                 #beat frequency -> meters

#slope of the range profile, a peak is where it crosses from + to -
range_diff_v = np.diff(mag_db)

#noise also makes + to - crossings, so only keep peaks that stand out from the noise floor
noise_floor_db = np.median(mag_db[(ranges > max_range) & (ranges < 10*max_range)]) #just past the ranges we care about
threshold_db = noise_floor_db + detection_threshold_db
peak_idx, _ = si.find_peaks(mag_db[ranges <= max_range], height=threshold_db, prominence=10) #peak must be 10 dB above the noise floor to be considered a detection
print("Detected targets (m):", np.round(ranges[peak_idx], 2))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7))

ax1.plot(freqs, mag_db)
ax1.set_xlim(0, 10000)
ax1.set_xlabel("Beat frequency (Hz)")
ax1.set_ylabel("Magnitude (dB)")
ax1.set_title("IF spectrum")
ax1.grid(True)

ax2.plot(ranges, mag_db)
ax2.plot(ranges[peak_idx], mag_db[peak_idx], "rx", label="Detected")
ax2.axhline(threshold_db, color="red", linestyle=":", linewidth=0.8, label="Threshold")
ax2.legend()
ax2.set_xlim(0, max_range)
ax2.set_xlabel("Range (m)")
ax2.set_ylabel("Magnitude (dB)")
ax2.set_title("Range profile")
ax2.grid(True)

for d in target_distances:                           #mark expected targets
    ax2.axvline(d, color="gray", linestyle="--", linewidth=0.8)

plt.tight_layout()
plt.show()