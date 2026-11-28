import os
import csv
import ast
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt


dataset_folder = "ptb-xl"
database_csv = os.path.join(dataset_folder, "ptbxl_database.csv")
statements_csv = os.path.join(dataset_folder, "scp_statements.csv")

beats_folder = "beats"
master_csv = "master_index.csv"

sampling_rate = 500
num_leads = 12
samples_before_r = 125
samples_after_r = 250
beat_length = samples_before_r + samples_after_r + 1


def load_code_to_class():
    code_to_class = {}
    with open(statements_csv, "r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            code = row[reader.fieldnames[0]]
            diagnostic_class = row["diagnostic_class"]
            if diagnostic_class != "":
                code_to_class[code] = diagnostic_class
    return code_to_class


def find_label(scp_codes_text, code_to_class):
    scp_codes = ast.literal_eval(scp_codes_text)
    found_classes = set()

    for code in scp_codes:
        if scp_codes[code] <= 0:
            continue
        if code in code_to_class:
            found_classes.add(code_to_class[code])

    if found_classes == {"MI"}:
        return "MI"
    if found_classes == {"NORM"}:
        return "NORM"
    return None


def get_filtered_patients():
    code_to_class = load_code_to_class()
    patients = []

    with open(database_csv, "r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            label = find_label(row["scp_codes"], code_to_class)
            if label is None:
                continue

            patient = {}
            patient["patient_id"] = int(float(row["patient_id"]))
            patient["record_path"] = row["filename_hr"]
            patient["label"] = label
            patients.append(patient)

    return patients


def load_ecg_record(record_path):
    dat_file = os.path.join(dataset_folder, record_path + ".dat")
    raw_data = np.fromfile(dat_file, dtype=np.int16)
    ecg = raw_data.reshape(-1, num_leads)
    ecg = ecg / 1000.0
    return ecg.T


def remove_baseline_wander(ecg):
    b, a = butter(4, 0.5, btype="low", fs=sampling_rate)
    reference_channel = np.mean(ecg, axis=0)
    baseline = filtfilt(b, a, reference_channel)
    corrected_ecg = ecg - baseline
    return corrected_ecg


def detect_r_peaks(lead_two):
    b, a = butter(2, [5, 15], btype="band", fs=sampling_rate)
    bandpassed = filtfilt(b, a, lead_two)

    derivative = np.diff(bandpassed, prepend=bandpassed[0])
    squared = derivative ** 2

    window_size = 75
    window = np.ones(window_size) / window_size
    integrated = np.convolve(squared, window, mode="same")

    min_distance = int(0.2 * sampling_rate)
    candidates, _ = find_peaks(integrated, distance=min_distance)

    first_two_seconds = integrated[:2 * sampling_rate]
    signal_level = 0.5 * np.max(first_two_seconds)
    noise_level = np.mean(first_two_seconds)

    accepted_peaks = []

    for peak in candidates:
        peak_value = integrated[peak]
        threshold = noise_level + 0.25 * (signal_level - noise_level)

        if peak_value > threshold:
            accepted_peaks.append(peak)
            signal_level = 0.125 * peak_value + 0.875 * signal_level
        else:
            noise_level = 0.125 * peak_value + 0.875 * noise_level

    r_peaks = []
    search_range = 50

    for peak in accepted_peaks:
        start = max(0, peak - search_range)
        end = min(len(lead_two), peak + search_range)
        local_segment = np.abs(lead_two[start:end])
        exact_r = start + np.argmax(local_segment)
        r_peaks.append(exact_r)

    r_peaks = np.unique(r_peaks)
    return r_peaks


def slice_beats(ecg, r_peaks):
    total_samples = ecg.shape[1]
    beats = []

    for r in r_peaks:
        if r < samples_before_r:
            continue
        if r + samples_after_r >= total_samples:
            continue

        start = r - samples_before_r
        end = r + samples_after_r + 1
        beat = ecg[:, start:end]
        beats.append(beat.astype(np.float32))

    return beats


def plot_record(ecg, r_peaks):
    lead_two = ecg[1]
    time_axis = np.arange(len(lead_two)) / sampling_rate

    plt.figure(figsize=(12, 4))
    plt.plot(time_axis, lead_two, label="Lead II")
    plt.plot(r_peaks / sampling_rate, lead_two[r_peaks], "ro", label="R-peaks")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (mV)")
    plt.legend()
    plt.show()


def main():
    os.makedirs(beats_folder, exist_ok=True)

    patients = get_filtered_patients()
    print("Total filtered records:", len(patients))

    beat_counter = 1

    with open(master_csv, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["patient_id", "file_name", "label"])

        for patient in patients:
            ecg = load_ecg_record(patient["record_path"])
            ecg = remove_baseline_wander(ecg)

            lead_two = ecg[1]
            r_peaks = detect_r_peaks(lead_two)
            beats = slice_beats(ecg, r_peaks)

            for beat in beats:
                file_name = "beat" + str(beat_counter) + ".npy"
                np.save(os.path.join(beats_folder, file_name), beat)
                writer.writerow([patient["patient_id"], file_name, patient["label"]])
                beat_counter = beat_counter + 1

    print("Total beats saved:", beat_counter - 1)


if __name__ == "__main__":
    main()