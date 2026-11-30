# import librosa
# import numpy as np

# file_path = "/Users/wayne/Personal_Project/red-nobu/tse/data/16807981165307472350.wav"
# audio_amplitude_arr, sr = librosa.load(file_path, sr=None)

# # Basic metadata
# duration = librosa.get_duration(y=audio_amplitude_arr, sr=sr)
# print(f"Sample Rate: {sr} Hz | Duration: {duration:.2f} sec | Total Samples: {len(audio_amplitude_arr)}")

# # Time-Domain Features
# rms_energy = np.mean(librosa.feature.rms(y=audio_amplitude_arr)) # Loudness/energy
# zcr = np.mean(librosa.feature.zero_crossing_rate(y=audio_amplitude_arr)) # Noisiness/percussiveness
# print(f"RMS Energy: {rms_energy:.4f} | Zero Crossing Rate: {zcr:.4f}")

# # 3. Frequency-Domain Features
# spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio_amplitude_arr, sr=sr)) # "Brightness"
# mfccs = librosa.feature.mfcc(y=audio_amplitude_arr, sr=sr, n_mfcc=13) # Timbre/tone shape
# print(f"Spectral Centroid: {spectral_centroid:.2f} Hz")
# print(f"MFCCs shape: {mfccs.shape}")


import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

file_path = "/Users/wayne/Personal_Project/red-nobu/tse/data/16807981165307472350.wav"
audio_amplitude_arr, sr = librosa.load(file_path, sr=None)

duration = librosa.get_duration(y=audio_amplitude_arr, sr=sr)
print(f"Sample Rate: {sr} Hz | Duration: {duration:.2f} sec | Total Samples: {len(audio_amplitude_arr)}")

# 1. Compute frame-level features (2D arrays -> squeeze to 1D for 1D features)
rms = librosa.feature.rms(y=audio_amplitude_arr, frame_length=400, hop_length=160)[0] # returns a 2D array with shape (1, n_frames), so we take the first row to get a 1D array, so just the n_frames values
    ## rms here is raw, unnormalised speech, so we can scale it to dB using librosa.amplitude_to_db(rms, ref=np.max) if we want to plot it in dB instead of linear amplitude.

print(pd.Series(rms).describe())
zcr = librosa.feature.zero_crossing_rate(y=audio_amplitude_arr, frame_length=400, hop_length=160)[0]
# print(pd.Series(zcr).describe())
centroid = librosa.feature.spectral_centroid(y=audio_amplitude_arr, sr=sr, n_fft=512, win_length=400, hop_length=160)[0]
mfccs = librosa.feature.mfcc(y=audio_amplitude_arr, sr=sr, n_mfcc=13, n_fft=512, win_length=400, hop_length=160) # returns a 2D array with shape (n_mfcc, n_frames)


    ## 16,000 khz sampling rate * 14.98 seconds = 239,680 samples, which is the total number of samples in the audio file. 
    ## 400 frame length / 16,000 khz sampling rate = 0.025 seconds (25 ms)
    ## 160 hop length / 16,000 khz sampling rate = 0.01 seconds (10 ms)
    ## So we get about 1,499 frames (239,680 / 160 = 1,498).


# 2. Convert frame indices to timestamps (in seconds) so plots line up on the x-axis
frames = np.arange(len(rms))
times = librosa.frames_to_time(frames, sr=sr)
mfcc_times = librosa.frames_to_time(np.arange(mfccs.shape[1]), sr=sr)

# 3. Plot waveform + features over time
fig, axes = plt.subplots(5, 1, figsize=(11, 10), sharex=True)

# Waveform
audio_times = np.linspace(0, duration, num=len(audio_amplitude_arr))
axes[0].plot(audio_times, audio_amplitude_arr, linewidth=0.6)
axes[0].set_ylabel("Amplitude")
axes[0].set_title("Waveform & Time-Varying Audio Features")

# RMS Energy
axes[1].plot(times, rms)
axes[1].set_ylabel("RMS")

# Zero Crossing Rate
axes[2].plot(times, zcr)
axes[2].set_ylabel("ZCR")

# Spectral Centroid
axes[3].plot(times, centroid)
axes[3].set_ylabel("Centroid (Hz)")

# MFCCs (heatmap shows how tone shape changes over time)
img = axes[4].imshow(
    mfccs,
    aspect="auto",
    origin="lower",
    extent=[mfcc_times[0], mfcc_times[-1], 0, mfccs.shape[0]],
)
axes[4].set_ylabel("MFCC #")
axes[4].set_xlabel("Time (sec)")
fig.colorbar(img, ax=axes[4], pad=0.01)

plt.tight_layout()
plt.show()