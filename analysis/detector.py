# analysis/detector.py
import numpy as np
import librosa

def detect_abnormalities(features):
    """
    Enhanced abnormality detection for heart sounds using librosa features.
    """
    abnormalities = []
    confidence_scores = {}
    
    # Check for murmur-like patterns using the spectrogram
    spec = features["spectrogram"]
    
    # Calculate frequency regions of interest
    spec_height = spec.shape[0]
    low_freq_region = slice(0, int(spec_height * 0.2))  # Lower 20% of frequencies
    mid_freq_region = slice(int(spec_height * 0.2), int(spec_height * 0.6))  # Middle frequencies
    high_freq_region = slice(int(spec_height * 0.6), spec_height)  # Higher frequencies
    
    # Analyze energy distribution
    low_freq_energy = np.mean(spec[low_freq_region, :])
    mid_freq_energy = np.mean(spec[mid_freq_region, :])
    high_freq_energy = np.mean(spec[high_freq_region, :])
    
    # Check for murmurs (often have energy in mid-frequencies between heart sounds)
    # Murmurs often have sustained energy in mid-frequencies
    if mid_freq_energy > -30 and mid_freq_energy > low_freq_energy - 5:
        abnormalities.append("Possible murmur detected (sustained mid-frequency energy)")
        confidence_scores["murmur"] = min(1.0, (mid_freq_energy + 50) / 20)  # Scale to 0-1
    
    # Check for irregular rhythms using tempo and beat consistency
    tempo = features["tempo"]
    if tempo < 50:
        abnormalities.append("Bradycardia detected (slow heart rate)")
        confidence_scores["bradycardia"] = min(1.0, (50 - tempo) / 20 + 0.5)
    elif tempo > 100:
        abnormalities.append("Tachycardia detected (elevated heart rate)")
        confidence_scores["tachycardia"] = min(1.0, (tempo - 100) / 40 + 0.5)
    
    # Check peak intervals for regularity (S1-S2 should be consistent)
    if "peaks" in features and len(features["peaks"]) >= 4:
        peak_times = librosa.frames_to_time(features["peaks"], sr=22050)
        intervals = np.diff(peak_times)
        interval_std = np.std(intervals)
        
        # High standard deviation in intervals suggests arrhythmia
        if interval_std > 0.08:  # Threshold based on typical variation
            abnormalities.append("Possible arrhythmia detected (irregular rhythm)")
            confidence_scores["arrhythmia"] = min(1.0, interval_std / 0.16)
    
    # Check for signal quality issues
    if "raw_audio" in features:
        raw_audio = np.array(features["raw_audio"])
        signal_noise_ratio = np.mean(np.abs(raw_audio)) / np.std(raw_audio)
        
        if signal_noise_ratio < 0.6:
            abnormalities.append("Poor signal quality - results may be less reliable")
            confidence_scores["poor_signal"] = min(1.0, (0.6 - signal_noise_ratio) / 0.3 + 0.5)
    
    # Calculate overall assessment
    is_normal = len(abnormalities) == 0 or (
        len(abnormalities) == 1 and "Poor signal quality" in abnormalities[0]
    )
    
    return {
        "abnormalities": abnormalities,
        "confidence_scores": confidence_scores,
        "is_normal": is_normal
    }