"""
Speaker Verification - Laptop Side
Records audio from microphone, extracts MFCCs, sends to Arduino Nicla Voice over serial.

Usage:
    python sv_serial.py --port COM3 --mode enroll
    python sv_serial.py --port COM3 --mode verify

Requirements:
    pip install pyserial sounddevice librosa numpy
"""

import argparse
import struct
import time
import numpy as np
import sounddevice as sd
import librosa
import serial

# === Must match sv_constants.h and training config ===
SAMPLE_RATE = 16000
N_MFCC = 13
N_FRAMES = 80
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 40
RECORD_DURATION = 2.0  # seconds to record (we'll crop to 80 frames)

# MFCC normalization stats from training (copy from sv_constants.h)
# These will be loaded from file or you can paste them here
MFCC_MEAN = None  # Will be set from sv_constants.h values
MFCC_STD = None


def load_constants_from_header(header_path="sv_constants.h"):
    """Parse MFCC mean and std from the sv_constants.h file."""
    global MFCC_MEAN, MFCC_STD

    with open(header_path, 'r') as f:
        content = f.read()

    # Extract mean array
    import re
    mean_match = re.search(r'sv_mfcc_mean\[\d+\]\s*=\s*\{([^}]+)\}', content)
    std_match = re.search(r'sv_mfcc_std\[\d+\]\s*=\s*\{([^}]+)\}', content)

    if mean_match and std_match:
        MFCC_MEAN = np.array([float(x.strip().rstrip('f')) for x in mean_match.group(1).split(',')])
        MFCC_STD = np.array([float(x.strip().rstrip('f')) for x in std_match.group(1).split(',')])
        print(f"Loaded normalization constants from {header_path}")
    else:
        print("WARNING: Could not parse constants. Using zeros/ones.")
        MFCC_MEAN = np.zeros(N_MFCC)
        MFCC_STD = np.ones(N_MFCC)


def record_audio(duration=RECORD_DURATION, sr=SAMPLE_RATE):
    """Record audio from the default microphone."""
    print(f"  Recording {duration}s... Speak now!")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()
    print(f"  Done. ({len(audio)} samples)")
    return audio


def extract_mfcc(audio, sr=SAMPLE_RATE):
    """
    Extract MFCCs matching the training pipeline exactly.
    Returns: (N_FRAMES, N_MFCC) normalized float32 array
    """
    # Normalize audio
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    # Extract MFCCs using librosa (same as training)
    mfccs = librosa.feature.mfcc(
        y=audio, sr=sr,
        n_mfcc=N_MFCC, n_fft=N_FFT,
        hop_length=HOP_LENGTH, n_mels=N_MELS
    ).T  # (time, N_MFCC)

    # Crop or pad to N_FRAMES
    if mfccs.shape[0] >= N_FRAMES:
        # Take the middle portion
        start = (mfccs.shape[0] - N_FRAMES) // 2
        mfccs = mfccs[start:start + N_FRAMES]
    else:
        pad_amount = N_FRAMES - mfccs.shape[0]
        mfccs = np.pad(mfccs, ((0, pad_amount), (0, 0)), mode='constant')

    # Normalize using training stats
    mfccs = (mfccs - MFCC_MEAN) / MFCC_STD

    return mfccs.astype(np.float32)


def send_mfcc_to_arduino(ser, mfcc_data, command):
    """
    Send MFCC data to Arduino over serial.

    Protocol:
        1. Send command byte: 'E' for enroll, 'V' for verify
        2. Send MFCC data as raw float32 bytes (N_FRAMES * N_MFCC * 4 bytes)
        3. Wait for Arduino response
    """
    # Send command
    ser.write(command.encode('ascii'))
    time.sleep(0.1)

    # Send MFCC as raw float32 bytes
    mfcc_bytes = mfcc_data.tobytes()  # N_FRAMES * N_MFCC * 4 bytes
    print(f"  Sending {len(mfcc_bytes)} bytes...")

    # Send in chunks to avoid buffer overflow
    CHUNK_SIZE = 256
    for i in range(0, len(mfcc_bytes), CHUNK_SIZE):
        chunk = mfcc_bytes[i:i + CHUNK_SIZE]
        ser.write(chunk)
        time.sleep(0.01)  # Small delay between chunks

    print(f"  Sent. Waiting for response...")

    # Read response from Arduino
    time.sleep(1.0)  # Give Arduino time to process
    response = ""
    while ser.in_waiting:
        response += ser.read(ser.in_waiting).decode('ascii', errors='ignore')
        time.sleep(0.1)

    return response.strip()


def enroll_speaker(ser, num_utterances=3):
    """Enroll a speaker with multiple utterances."""
    print(f"\n=== ENROLLMENT ({num_utterances} utterances) ===")
    print("You will be asked to speak a phrase multiple times.\n")

    for i in range(num_utterances):
        input(f"Press Enter to record utterance {i+1}/{num_utterances}...")
        audio = record_audio()
        mfcc = extract_mfcc(audio)
        print(f"  MFCC shape: {mfcc.shape}, range: [{mfcc.min():.2f}, {mfcc.max():.2f}]")

        response = send_mfcc_to_arduino(ser, mfcc, 'E')
        print(f"  Arduino: {response}\n")

    # Send finalize enrollment command
    ser.write(b'F')
    time.sleep(0.5)
    response = ""
    while ser.in_waiting:
        response += ser.read(ser.in_waiting).decode('ascii', errors='ignore')
        time.sleep(0.1)
    print(f"Enrollment result: {response}")


def verify_speaker(ser):
    """Verify a speaker against the enrolled template."""
    print("\n=== VERIFICATION ===")
    input("Press Enter to record...")
    audio = record_audio()
    mfcc = extract_mfcc(audio)
    print(f"  MFCC shape: {mfcc.shape}, range: [{mfcc.min():.2f}, {mfcc.max():.2f}]")

    response = send_mfcc_to_arduino(ser, mfcc, 'V')
    print(f"\nResult: {response}")


def main():
    parser = argparse.ArgumentParser(description='Speaker Verification - Laptop Side')
    parser.add_argument('--port', type=str, required=True, help='Serial port (e.g., COM3)')
    parser.add_argument('--baud', type=int, default=115200, help='Baud rate')
    parser.add_argument('--mode', type=str, choices=['enroll', 'verify', 'interactive'],
                        default='interactive', help='Operation mode')
    parser.add_argument('--constants', type=str, default='sv_constants.h',
                        help='Path to sv_constants.h')
    parser.add_argument('--enroll-count', type=int, default=3,
                        help='Number of enrollment utterances')
    args = parser.parse_args()

    # Load normalization constants
    load_constants_from_header(args.constants)

    # Open serial connection
    print(f"Connecting to {args.port} at {args.baud} baud...")
    ser = serial.Serial(args.port, args.baud, timeout=2)
    time.sleep(2)  # Wait for Arduino to reset

    # Flush any startup messages
    while ser.in_waiting:
        print(f"  Arduino: {ser.readline().decode('ascii', errors='ignore').strip()}")

    if args.mode == 'enroll':
        enroll_speaker(ser, args.enroll_count)
    elif args.mode == 'verify':
        verify_speaker(ser)
    else:
        # Interactive mode
        print("\n=== Speaker Verification System ===")
        print("Commands: [e]nroll, [v]erify, [q]uit\n")
        while True:
            cmd = input("Command: ").strip().lower()
            if cmd == 'e':
                enroll_speaker(ser, args.enroll_count)
            elif cmd == 'v':
                verify_speaker(ser)
            elif cmd == 'q':
                break
            else:
                print("Unknown command. Use e/v/q.")

    ser.close()
    print("Done.")


if __name__ == '__main__':
    main()
