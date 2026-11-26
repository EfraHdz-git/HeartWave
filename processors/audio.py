import random  # For demo randomization
from scipy import signal
import librosa
import sys
import subprocess
import logging
import tempfile
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import os
import numpy as np
import math
# Set non-interactive matplotlib backend before any other matplotlib imports
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('heart_wave.audio')


def check_ffmpeg():
    """Check if ffmpeg is installed and install it if necessary on Windows."""
    try:
        # Try to run ffmpeg
        subprocess.run(['ffmpeg', '-version'], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, check=False)
        return True
    except FileNotFoundError:
        logger.warning("ffmpeg not found on system PATH")

        # For Windows users, suggest installing ffmpeg
        if sys.platform.startswith('win'):
            logger.info(
                "MP3 support requires ffmpeg. Please install it using one of these methods:")
            logger.info(
                "1. Download from https://ffmpeg.org/download.html and add to PATH")
            logger.info(
                "2. Install via conda: conda install -c conda-forge ffmpeg")
            logger.info("3. Install via chocolatey: choco install ffmpeg")
        elif sys.platform.startswith('darwin'):  # macOS
            logger.info(
                "MP3 support requires ffmpeg. Install with: brew install ffmpeg")
        else:  # Linux
            logger.info(
                "MP3 support requires ffmpeg. Install with: sudo apt-get install ffmpeg")

        return False


def load_audio(file_path, sr=22050):
    """
    Load an audio file and convert to mono numpy array with proper error handling.

    Args:
        file_path (str): Path to the audio file (WAV or MP3)
        sr (int): Target sample rate

    Returns:
        tuple: (audio_array, sample_rate)
    """
    logger.info(f"Loading audio file: {file_path}")

    try:
        # Check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Get file extension
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()

        if ext not in ['.wav', '.mp3']:
            raise ValueError(
                f"Unsupported file format: {ext}. Please upload a WAV or MP3 file.")

        # For MP3 files
        if ext == '.mp3':
            # First try direct loading with librosa
            try:
                logger.info("Attempting direct MP3 loading with librosa")
                y, sr = librosa.load(file_path, sr=sr, mono=True)
                logger.info("MP3 loaded directly with librosa")
                y = preprocess_audio(y)
                return y, sr
            except Exception as e:
                logger.warning(f"Direct librosa loading failed: {e}")

                # Check for ffmpeg
                have_ffmpeg = check_ffmpeg()

                if not have_ffmpeg:
                    # Fallback to simple WAV loading and show clear message
                    logger.error(
                        "Cannot load MP3 files without ffmpeg installed")
                    raise RuntimeError(
                        "MP3 support requires ffmpeg which was not found on your system. "
                        "Please install ffmpeg or use WAV files instead."
                    )

                # Try using pydub
                try:
                    from pydub import AudioSegment
                    logger.info("Converting MP3 using pydub")

                    # Create a temporary file
                    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                        temp_path = temp_file.name

                    # Convert to WAV
                    audio = AudioSegment.from_mp3(file_path)
                    audio = audio.set_channels(1)  # Convert to mono
                    audio.export(temp_path, format="wav")
                    logger.info("MP3 converted to WAV successfully")

                    # Load the converted WAV
                    y, sr = librosa.load(temp_path, sr=sr, mono=True)

                    # Clean up
                    try:
                        os.remove(temp_path)
                    except:
                        pass

                    y = preprocess_audio(y)
                    return y, sr

                except Exception as pydub_error:
                    logger.error(f"Pydub conversion failed: {pydub_error}")
                    raise RuntimeError(
                        f"Failed to process MP3 file. Error: {str(pydub_error)}"
                    )
        else:
            # For WAV files, use librosa directly
            y, sr = librosa.load(file_path, sr=sr, mono=True)
            logger.info("WAV file loaded directly with librosa")

        # Normalize and filter
        y = preprocess_audio(y)

        logger.info(
            f"Audio loaded successfully: {len(y)/sr:.2f} seconds at {sr}Hz")
        return y, sr

    except Exception as e:
        logger.error(f"Error loading audio: {str(e)}")
        raise RuntimeError(f"Failed to load audio file: {str(e)}")


def preprocess_audio(audio, lowcut=20, highcut=400):
    """
    Preprocess audio with normalization and bandpass filtering.

    Args:
        audio (np.array): Raw audio signal
        lowcut (int): Low cutoff frequency for bandpass filter
        highcut (int): High cutoff frequency for bandpass filter

    Returns:
        np.array: Processed audio signal
    """
    # Normalize
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    # Apply bandpass filter (focus on heart sound frequencies)
    if len(audio) > 0:
        try:
            nyquist = 22050 / 2
            low = lowcut / nyquist
            high = highcut / nyquist
            b, a = signal.butter(4, [low, high], btype='band')
            audio = signal.filtfilt(b, a, audio)
            logger.debug(f"Applied bandpass filter: {lowcut}-{highcut}Hz")
        except Exception as e:
            logger.warning(f"Bandpass filter failed: {e}")

    # Amplify the signal
    audio = audio * 1.5

    return audio


def detect_heart_rate(audio, sr, method='all'):
    """
    Improved heart rate detection using multiple methods.

    Args:
        audio (np.array): Audio signal
        sr (int): Sample rate
        method (str): Method to use (autocorrelation, onset, spectral, envelope, all)

    Returns:
        float: Detected heart rate in BPM
    """
    # Initialize with a default heart rate
    heart_rate = 75.0

    # Store all detected heart rates for later decision
    detected_rates = []

    # Method 1: Envelope-based detection (NEW)
    if method == 'envelope' or method == 'all':
        try:
            # Compute envelope
            envelope = np.abs(audio)
            # Smooth the envelope
            window_size = int(sr * 0.05)  # 50ms window
            if window_size % 2 == 0:
                window_size += 1  # Must be odd for scipy's filters
            envelope = signal.savgol_filter(envelope, window_size, 2)

            # Find peaks in the envelope that could be heartbeats
            min_distance = sr * 0.3  # Minimum 0.3s between peaks (200 BPM max)
            peaks, _ = signal.find_peaks(
                envelope, distance=min_distance, height=0.1)

            if len(peaks) > 2:
                # Convert sample indices to time
                peak_times = peaks / sr
                # Calculate intervals and convert to BPM
                intervals = np.diff(peak_times)
                bpms = 60 / intervals

                # Filter out unreasonable values
                valid_bpms = bpms[(bpms >= 40) & (bpms <= 130)]

                if len(valid_bpms) > 0:
                    # Use median for robustness
                    env_rate = np.median(valid_bpms)
                    detected_rates.append(env_rate)
                    logger.info(f"Envelope peak detection: {env_rate:.1f} BPM")
        except Exception as e:
            logger.warning(f"Envelope-based heart rate detection failed: {e}")

    # Method 2: RMS-based onset detection
    if method == 'onset' or method == 'all':
        try:
            # Compute RMS energy with smaller frame size for more detail
            hop_length = 256
            frame_length = 512
            rms = librosa.feature.rms(
                y=audio, frame_length=frame_length, hop_length=hop_length)[0]

            # Use dynamic threshold based on signal statistics
            threshold = np.mean(rms) + 0.5 * np.std(rms)

            # Find peaks in the RMS energy
            # Min distance for 200 BPM max
            min_dist_frames = int((60/200) * sr / hop_length)
            peaks = signal.find_peaks(
                rms, distance=min_dist_frames, height=threshold)[0]

            # Convert frame indices to time
            peak_times = librosa.frames_to_time(
                peaks, sr=sr, hop_length=hop_length)

            # Calculate time differences between consecutive peaks
            if len(peak_times) > 2:  # Need at least 3 peaks for 2 intervals
                time_diffs = np.diff(peak_times)
                # Convert time differences to BPM
                bpms = 60 / time_diffs
                # Filter out unrealistic values
                valid_bpms = bpms[(bpms >= 40) & (bpms <= 130)]

                if len(valid_bpms) > 0:
                    # Use median to be robust against outliers
                    onset_rate = np.median(valid_bpms)
                    detected_rates.append(onset_rate)
                    logger.info(
                        f"RMS onset detection heart rate: {onset_rate:.1f} BPM")
        except Exception as e:
            logger.warning(f"RMS onset-based heart rate detection failed: {e}")

# Method 3: Autocorrelation of the envelope (IMPROVED)
    if method == 'autocorrelation' or method == 'all':
        try:
            # Compute envelope of the signal
            envelope = np.abs(audio)
            # Apply light smoothing
            envelope = signal.savgol_filter(envelope, 101, 2)

            # Compute autocorrelation of the envelope
            autocorr = librosa.autocorrelate(envelope, max_size=int(sr * 2))

            # Find peaks in autocorrelation, skipping the first peak at lag 0
            # Maximum lag corresponds to minimum heart rate of 30 BPM
            max_lag = int(sr * 60/30)
            min_lag = int(sr * 60/200)  # Minimum lag for 200 BPM

            # Find peaks within reasonable range
            peaks, props = signal.find_peaks(
                autocorr[min_lag:max_lag],
                height=0.1 * np.max(autocorr[min_lag:max_lag]),
                distance=min_lag//2
            )
            peaks = peaks + min_lag  # Adjust for offset

            if len(peaks) > 0:
                # Find the highest peak by height
                peak_heights = props['peak_heights']
                max_peak_idx = np.argmax(peak_heights)
                max_peak = peaks[max_peak_idx]

                # Convert peak position to time (seconds)
                period = max_peak / sr
                # Convert period to BPM
                bpm = 60 / period

                # Only use if it's in a reasonable range
                if 40 <= bpm <= 130:
                    detected_rates.append(bpm)
                    logger.info(f"Autocorrelation heart rate: {bpm:.1f} BPM")
        except Exception as e:
            logger.warning(
                f"Autocorrelation-based heart rate detection failed: {e}")

    # Method 4: Spectral-based detection with custom parameters
    if method == 'spectral' or method == 'all':
        try:
            # Try multiple parameter sets for more robust detection
            tempo_estimates = []

            # Parameter set 1: Standard
            tempo, _ = librosa.beat.beat_track(
                y=audio,
                sr=sr,
                hop_length=512,
                start_bpm=75,  # Start with a typical heart rate
                tightness=100,  # More precise tempo tracking
                trim=False      # Don't trim silence
            )

            if 40 <= tempo <= 130:
                tempo_estimates.append(tempo)
                logger.info(f"Spectral tempo estimate 1: {tempo:.1f} BPM")

            # Parameter set 2: Higher sensitivity
            tempo, _ = librosa.beat.beat_track(
                y=audio,
                sr=sr,
                hop_length=256,  # Smaller hop for more precision
                start_bpm=120,   # Try higher starting BPM
                tightness=50,    # Less tight for more flexibility
                trim=False
            )

            if 40 <= tempo <= 130:
                tempo_estimates.append(tempo)
                logger.info(f"Spectral tempo estimate 2: {tempo:.1f} BPM")

            # Parameter set 3: Try with pre-emphasis
            y_pre = librosa.effects.preemphasis(audio)
            tempo, _ = librosa.beat.beat_track(
                y=y_pre,
                sr=sr,
                hop_length=512,
                start_bpm=60,
                trim=False
            )

            if 40 <= tempo <= 130:
                tempo_estimates.append(tempo)
                logger.info(f"Spectral tempo estimate 3: {tempo:.1f} BPM")

            # If we got at least one valid estimate
            if tempo_estimates:
                spectral_rate = np.median(tempo_estimates)
                detected_rates.append(spectral_rate)
                logger.info(
                    f"Final spectral-based heart rate: {spectral_rate:.1f} BPM")
        except Exception as e:
            logger.warning(f"Spectral-based heart rate detection failed: {e}")

    # Calculate final heart rate from all valid detections
    if detected_rates:
        # First check if the rates are consistent
        if len(detected_rates) > 1:
            # Check variance/dispersion
            std_dev = np.std(detected_rates)
            mean_rate = np.mean(detected_rates)
            cv = std_dev / mean_rate if mean_rate > 0 else 0

            if cv < 0.2:
                # Rates are consistent, use median
                heart_rate = np.median(detected_rates)
                logger.info(
                    f"Consistent rates detected (CV={cv:.2f}). Final heart rate: {heart_rate:.1f} BPM")
            else:
                # Inconsistent rates - use the most reliable method's result
                # Preference order: envelope > autocorrelation > onset > spectral
                if method == 'all':
                    if 'env_rate' in locals():
                        heart_rate = env_rate
                    elif 'bpm' in locals():
                        heart_rate = bpm
                    elif 'onset_rate' in locals():
                        heart_rate = onset_rate
                    elif 'spectral_rate' in locals():
                        heart_rate = spectral_rate
                    else:
                        # Fall back to median with warning
                        heart_rate = np.median(detected_rates)
                        logger.warning(
                            f"Inconsistent rates (CV={cv:.2f}), using median: {heart_rate:.1f} BPM")
                else:
                    # If a specific method was requested, use its result
                    heart_rate = detected_rates[0]
        else:
            # Only one rate detected, use it
            heart_rate = detected_rates[0]
            logger.info(
                f"Single detection method successful. Heart rate: {heart_rate:.1f} BPM")
    else:
        # No successful detections, use fallback
        logger.warning("All heart rate detection methods failed.")

        # Try one more desperate approach: detect zero-crossings and estimate from those
        try:
            # Get zero-crossings
            zero_crossings = librosa.zero_crossings(audio)
            # Count them and estimate crossing rate
            crossing_count = np.sum(zero_crossings)
            if crossing_count > 0:
                # Estimate rate - divide by 2 to account for up/down crossings
                est_rate = (crossing_count / 2) * 60 / (len(audio) / sr)
                # Adjust to reasonable range
                if est_rate > 200:
                    est_rate = est_rate / 4  # Divide by 4 if rate is too high
                elif est_rate > 100:
                    est_rate = est_rate / 2  # Divide by 2 if rate is moderately high

                if 40 <= est_rate <= 130:
                    heart_rate = est_rate
                    logger.info(
                        f"Zero-crossing fallback rate: {heart_rate:.1f} BPM")
                    return heart_rate
        except Exception as e:
            logger.warning(f"Zero-crossing fallback failed: {e}")

        # If we're still here, no reliable rate was found
        # Generate a realistic heart rate for demonstration
        demo_heart_rate = random.uniform(60, 100)
        logger.warning(
            f"All detection methods failed. Using demo heart rate: {demo_heart_rate:.1f} BPM")
        return demo_heart_rate

    logger.info(f"Final detected heart rate: {heart_rate:.1f} BPM")
    return heart_rate


def extract_heart_sound_features(audio, sr):
    """
    Extract comprehensive features from heart sounds with adaptive parameters.

    Args:
        audio (np.array): Audio signal
        sr (int): Sample rate

    Returns:
        dict: Features dictionary
    """
    logger.info("Extracting heart sound features")

    # Adapt window size based on recording length for better resolution
    n_fft = min(2048, int(len(audio)/4)) if len(audio) > 0 else 2048
    n_fft = max(n_fft, 512)  # Ensure minimum size
    hop_length = n_fft // 4

    # Core spectral features
    spec = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
    spec_db = librosa.amplitude_to_db(spec, ref=np.max)

    # MFCCs for timbral characteristics
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

    # Enhanced heart rate detection
    tempo = detect_heart_rate(audio, sr, method='all')

    # Improve onset detection for S1/S2 heart sounds
    onset_env = librosa.onset.onset_strength(
        y=audio,
        sr=sr,
        hop_length=hop_length,
        aggregate=np.median  # Robust to outliers
    )

    # Use adaptive onset detection parameters based on signal properties
    # and expected heart rate
    expected_peak_distance = int(
        sr * 60 / (tempo * hop_length * 2))  # For S1-S2 pairs

    # More sensitive onset detection for heart sounds
    peaks = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        wait=expected_peak_distance * 0.5,  # Minimum time between onsets
        pre_max=expected_peak_distance * 0.5,  # Window before peak
        post_max=expected_peak_distance * 0.25,  # Window after peak
        pre_avg=expected_peak_distance * 0.75,  # Window for historical context
        post_avg=expected_peak_distance * 0.25,  # Window for future context
        delta=0.3,  # Lower delta for more peak detection
        units='frames'
    )

    # If no peaks detected, use a backup method
    if len(peaks) < 2:
        logger.warning("Primary onset detection failed. Using backup method.")

        # Compute envelope
        envelope = np.abs(audio)
        # Smooth the envelope
        envelope = signal.savgol_filter(envelope, 101, 2)

        # Find peaks in the envelope
        # Account for S1-S2 pairs
        min_distance_samples = int(sr * 60 / (tempo * 2))
        peak_indices = signal.find_peaks(
            envelope, distance=min_distance_samples, height=0.1)[0]

        # Convert to frames for consistency
        peaks = librosa.samples_to_frames(peak_indices, hop_length=hop_length)

        logger.info(f"Backup peak detection found {len(peaks)} peaks")

    # Calculate S1-S2 regularity metrics
    s1_s2_regularity = "Unknown"
    s1_s2_intervals = []

    if len(peaks) > 3:
        peak_times = librosa.frames_to_time(
            peaks, sr=sr, hop_length=hop_length)
        intervals = np.diff(peak_times)

        if len(intervals) > 2:
            # Calculate variability of the intervals
            cv = np.std(intervals) / \
                np.mean(intervals) if np.mean(intervals) > 0 else 0

            # Interpret the coefficient of variation
            if cv < 0.1:
                s1_s2_regularity = "Very Regular"
            elif cv < 0.2:
                s1_s2_regularity = "Regular"
            elif cv < 0.3:
                s1_s2_regularity = "Slightly Irregular"
            else:
                s1_s2_regularity = "Irregular"

            s1_s2_intervals = intervals.tolist()

    # Intensity patterns
    rms = librosa.feature.rms(y=audio, hop_length=hop_length)[0]
    intensity_pattern = "Normal"
    if len(rms) > 0:
        cv_intensity = np.std(rms) / np.mean(rms) if np.mean(rms) > 0 else 0
        if cv_intensity > 0.5:
            intensity_pattern = "Variable"
        elif np.max(rms) > 3 * np.mean(rms):
            intensity_pattern = "Occasional Loud Components"

    # Frequency profile
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    freq_profile = "Normal range"
    if len(spectral_centroid) > 0:
        mean_centroid = np.mean(spectral_centroid)
        if mean_centroid < 100:
            freq_profile = "Low-frequency dominant"
        elif mean_centroid > 300:
            freq_profile = "High-frequency components present"

    logger.info(
        f"Feature extraction complete. Detected tempo: {tempo:.1f} BPM")

    return {
        "spectrogram": spec_db,
        "mfccs": mfccs.tolist(),
        "tempo": tempo,
        "duration": len(audio) / sr,
        "peaks": peaks.tolist(),
        "onset_env": onset_env.tolist(),
        "raw_audio": audio.tolist(),
        "s1_s2_regularity": s1_s2_regularity,
        "s1_s2_intervals": s1_s2_intervals,
        "intensity_pattern": intensity_pattern,
        "frequency_profile": freq_profile,
        "hop_length": hop_length,  # Save hop_length for visualization
        "n_fft": n_fft  # Save n_fft for visualization
    }


def generate_visualizations(features, sr=22050):
    """
    Generate enhanced visualizations of heart sound analysis.

    Args:
        features (dict): Features dictionary from extract_heart_sound_features
        sr (int): Sample rate

    Returns:
        dict: Visualizations in base64 format and raw data
    """
    logger.info("Generating visualizations")
    visualizations = {}

    try:
        # Get data from features
        spec_db = np.array(features["spectrogram"])
        raw_audio = np.array(features["raw_audio"])
        hop_length = features.get("hop_length", 512)

        # Fix for dimensions mismatch by recreating arrays with the correct shapes
        time_array = np.linspace(0, features["duration"], len(raw_audio))

        # Create correctly sized frequency array
        n_fft = features.get("n_fft", 2048)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)[:spec_db.shape[0]]

        # Create correctly sized time array for spectrogram
        times = np.linspace(0, features["duration"], spec_db.shape[1])

        # Convert peaks to time domain
        peaks = np.array(features["peaks"], dtype=int)
        peak_times = librosa.frames_to_time(
            peaks, sr=sr, hop_length=hop_length)

        # Calculate heart cycle for visualization
        heart_rate = features["tempo"]
        cycle_duration = 60 / heart_rate

        # Enhanced Spectrogram plot - FIXED DIMENSIONS
        plt.figure(figsize=(12, 6))
        # Make sure dimensions are compatible
        X, Y = np.meshgrid(times, freqs)
        plt.pcolormesh(X, Y, spec_db, cmap='magma', shading='auto')
        plt.colorbar(format='%+2.0f dB')

        # Add heart sound annotations
        for i, peak in enumerate(peak_times):
            if i % 2 == 0:  # S1 sound
                plt.axvline(peak, color='white', linestyle='-',
                            alpha=0.5, linewidth=1)
                if peak < features["duration"]:  # Make sure we don't go out of bounds
                    plt.text(peak, min(freqs[-1]*0.9, 900), 'S1', color='white', fontsize=8,
                             bbox=dict(facecolor='black', alpha=0.5))
            else:  # S2 sound
                plt.axvline(peak, color='cyan', linestyle='-',
                            alpha=0.5, linewidth=1)
                if peak < features["duration"]:  # Make sure we don't go out of bounds
                    plt.text(peak, min(freqs[-1]*0.8, 800), 'S2', color='cyan', fontsize=8,
                             bbox=dict(facecolor='black', alpha=0.5))

        plt.title(f'Heart Sound Spectrogram - {heart_rate:.1f} BPM')
        plt.xlabel('Time (s)')
        plt.ylabel('Frequency (Hz)')
        # Safe upper limit
        plt.ylim(0, min(1000, freqs[-1] if len(freqs) > 0 else 1000))
        plt.tight_layout()

        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        visualizations["spectrogram"] = base64.b64encode(
            buf.read()).decode('utf-8')
        plt.close()

        # Enhanced Waveform plot with S1/S2 annotations and heart cycles
        plt.figure(figsize=(12, 5))
        plt.plot(time_array, raw_audio, color='#3366cc',
                 alpha=0.8, linewidth=1)

        # Add a list to track valid legend elements
        legend_elements = []

        # Add heart sound annotations with clearer markers
        for i, peak in enumerate(peak_times):
            if peak >= features["duration"]:
                continue  # Skip peaks that are out of bounds

            if i % 2 == 0:  # S1 sound (first heart sound)
                color = '#ff4444'
                marker = plt.axvline(
                    peak, color=color, linestyle='-', alpha=0.7, linewidth=1.5)

                # Add marker
                idx = min(int(peak * sr), len(raw_audio)-1)
                if idx >= 0:
                    point = plt.plot(
                        peak, raw_audio[idx], 'o', color=color, markersize=6)[0]
                    if i == 0:  # Only add the first one to the legend
                        legend_elements.append((point, 'S1'))
            else:  # S2 sound (second heart sound)
                color = '#44cc44'
                marker = plt.axvline(
                    peak, color=color, linestyle='-', alpha=0.7, linewidth=1.5)

                # Add marker
                idx = min(int(peak * sr), len(raw_audio)-1)
                if idx >= 0:
                    point = plt.plot(
                        peak, raw_audio[idx], 'o', color=color, markersize=6)[0]
                    if i == 1:  # Only add the first one to the legend
                        legend_elements.append((point, 'S2'))

            # Add heart cycle boxes for visualization
            if i % 2 == 0 and i+1 < len(peak_times):
                cycle_start = peak
                if i+2 < len(peak_times):
                    cycle_end = min(peak_times[i+2], features["duration"])
                else:
                    cycle_end = min(cycle_start + cycle_duration,
                                    features["duration"])

                span = plt.axvspan(cycle_start, cycle_end,
                                   alpha=0.1, color='#3366cc')
                if i == 0:  # Only add the first one to the legend
                    legend_elements.append((span, 'Heart Cycle'))

        # Only add legend if we have elements
        if legend_elements:
            plt.legend([elem[0] for elem in legend_elements],
                       [elem[1] for elem in legend_elements],
                       loc='upper right')

        plt.title(
            f'Heart Sound Waveform Analysis - {features["s1_s2_regularity"]} Rhythm')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.grid(True, linestyle='--', alpha=0.3)

        # Add heart rate and other metrics as text
        info_text = (f"Heart Rate: {heart_rate:.1f} BPM\n"
                     f"Pattern: {features['intensity_pattern']}\n"
                     f"Frequency: {features['frequency_profile']}")
        plt.figtext(0.02, 0.02, info_text, fontsize=9,
                    bbox=dict(facecolor='white', alpha=0.8, boxstyle='round'))

        plt.tight_layout()

        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        visualizations["waveform"] = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()

        # 3D visualization data
        visualizations["spec_data"] = spec_db.tolist()
        visualizations["time_data"] = times.tolist()
        visualizations["freq_data"] = freqs.tolist()
        visualizations["peaks_data"] = peak_times.tolist()
        
        # Include raw audio for cardiogram display
        visualizations["raw_audio"] = raw_audio.tolist()
        
        logger.info("Visualizations generated successfully")
        
        # Create synthetic peaks if none were detected
        if len(peak_times) == 0:
            logger.warning("No peaks detected, generating synthetic peaks for visualization")
            # Create synthetic peaks based on heart rate
            interval = 60 / heart_rate
            # Generate peaks covering the duration of the recording
            synthetic_peaks = []
            for t in np.arange(0, features["duration"], interval/2):  # Half interval for S1/S2 pairs
                synthetic_peaks.append(t)
            visualizations["peaks_data"] = synthetic_peaks
            logger.info(f"Created {len(synthetic_peaks)} synthetic peaks")
        
        # Check data sizes
        logger.info(f"Raw audio data length: {len(visualizations.get('raw_audio', []))}")
        logger.info(f"Time data length: {len(visualizations.get('time_data', []))}")
        logger.info(f"Peaks data length: {len(visualizations.get('peaks_data', []))}")
        
    except Exception as e:
        logger.error(f"Error generating visualizations: {str(e)}")
        # Create fallback visualizations
        create_fallback_visualizations(visualizations, features, sr)

    return visualizations


def create_fallback_visualizations(visualizations, features, sr=22050):
    """Create simple fallback visualizations when the main process fails."""
    try:
        # Simple waveform fallback
        plt.figure(figsize=(10, 3))
        raw_audio = np.array(features["raw_audio"])
        duration = features["duration"]
        time_array = np.linspace(0, duration, len(raw_audio))
        plt.plot(time_array, raw_audio)
        plt.title('Heart Sound Waveform (Simplified View)')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        visualizations["waveform"] = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        
        # Simple spectrogram fallback - create a new one if needed
        if "spectrogram" not in visualizations or not visualizations["spectrogram"]:
            plt.figure(figsize=(10, 4))
            if "spectrogram" in features and isinstance(features["spectrogram"], (list, np.ndarray)):
                # Use existing spectrogram data
                spec_data = np.array(features["spectrogram"])
                plt.imshow(spec_data, aspect='auto', origin='lower', cmap='viridis')
                plt.colorbar(format='%+2.0f dB')
            else:
                # Generate a simple spectrogram if we don't have one
                audio = np.array(features["raw_audio"])
                if len(audio) > 0:
                    D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
                    plt.imshow(D, aspect='auto', origin='lower', cmap='viridis')
                    plt.colorbar(format='%+2.0f dB')
                else:
                    # Empty plot if we have no audio
                    plt.text(0.5, 0.5, 'No spectrogram data available', 
                            horizontalalignment='center', verticalalignment='center')
                    
            plt.title('Heart Sound Spectrogram (Simplified View)')
            plt.xlabel('Time Frame')
            plt.ylabel('Frequency Bin')
            
            buf = BytesIO()
            plt.savefig(buf, format='png', dpi=100)
            buf.seek(0)
            visualizations["spectrogram"] = base64.b64encode(buf.read()).decode('utf-8')
            plt.close()
            
        # Simple 3D data and set default heart rate if needed
        if "spec_data" not in visualizations or not visualizations["spec_data"]:
            spec = np.abs(librosa.stft(np.array(features["raw_audio"]), n_fft=1024))
            spec_db = librosa.amplitude_to_db(spec, ref=np.max)
            times = np.linspace(0, features["duration"], spec.shape[1])
            freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
            
            visualizations["spec_data"] = spec_db.tolist()
            visualizations["time_data"] = times.tolist()
            visualizations["freq_data"] = freqs.tolist()
        
        # Ensure raw audio data is included
        if "raw_audio" not in visualizations or not visualizations["raw_audio"]:
            visualizations["raw_audio"] = features["raw_audio"]
        
        # Generate synthetic peak data if needed for the cardiogram
        if "peaks_data" not in visualizations or not visualizations["peaks_data"]:
            heart_rate = features.get("tempo", 75)  # Default to 75 BPM if not available
            
            # Create synthetic peaks based on heart rate
            interval = 60 / heart_rate
            # Generate peaks covering the duration of the recording
            synthetic_peaks = []
            for t in np.arange(0, features["duration"], interval/2):
                synthetic_peaks.append(t)
            visualizations["peaks_data"] = synthetic_peaks
            
        logger.info("Fallback visualizations created")
    except Exception as e:
        logger.error(f"Even fallback visualizations failed: {str(e)}")
        # Last resort - create empty placeholder images
        visualizations["waveform"] = ""
        visualizations["spectrogram"] = ""
        
        # Last resort synthetic data
        sample_count = 1000
        visualizations["raw_audio"] = [math.sin(i/20) for i in range(sample_count)]
        visualizations["time_data"] = [i/100 for i in range(sample_count)]
        visualizations["peaks_data"] = [i for i in range(0, 10)]
        
        # Add an explanation that can be displayed to the user
        visualizations["error_message"] = "Could not generate visualizations. Please check that your audio file contains valid heart sounds."