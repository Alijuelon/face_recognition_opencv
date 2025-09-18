import cv2
import face_recognition
import numpy as np
import pickle
import time
import os

DATA_FILE = "face_dataset/face_data.pkl"
video_url = 0 

def load_data():
    """Memuat data wajah yang tersimpan dari file."""
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, 'rb') as f:
            encodings, names = pickle.load(f)
            return encodings, names
    return [], []

def save_data(encodings, names):
    """Menyimpan data wajah ke file."""
    with open(DATA_FILE, 'wb') as f:
        pickle.dump((encodings, names), f)

def draw_info(frame, text, pos, color=(0, 255, 0)):
    """Fungsi pembantu untuk menggambar teks di frame."""
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

def enroll_face():
    """Mendaftarkan wajah baru."""
    cap = cv2.VideoCapture(video_url)
    if not cap.isOpened():
        print(f"Error: Tidak dapat mengakses kamera.")
        return

    name = input("Masukkan nama: ")
    encodings = []
    
    print("📸 Arahkan wajah ke kamera. Mengambil 25 sampel...")
    
    while len(encodings) <25:
        ret, frame = cap.read()
        if not ret: break
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        
        if face_locations:
            for (top, right, bottom, left) in face_locations:
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            if face_encodings:
                encodings.append(face_encodings[0])
                print(f"✅ Sampel {len(encodings)}/25 berhasil diambil.")
                
        draw_info(frame, f"Sampel: {len(encodings)}/25", (10, 30))
        cv2.imshow("Pendaftaran Wajah", frame)
        if cv2.waitKey(1) == ord('q'): break
        
    cap.release()
    cv2.destroyAllWindows()
    
    if encodings:
        existing_encodings, existing_names = load_data()
        all_encodings = existing_encodings + encodings
        all_names = existing_names + [name] * len(encodings)
        save_data(all_encodings, all_names)
        print(f"✅ Data wajah {name} berhasil disimpan dengan {len(encodings)} sampel.")
    else:
        print("⚠️ Pendaftaran dibatalkan atau tidak ada wajah yang terdeteksi.")

def recognize_face():
    """Mengenali wajah secara real-time."""
    known_encodings, known_names = load_data()
    if not known_encodings:
        print("⚠️ Tidak ada data wajah. Daftarkan wajah terlebih dahulu.")
        return
    
    print(f"✅ Data dimuat untuk {len(set(known_names))} orang.")
    cap = cv2.VideoCapture(video_url)
    if not cap.isOpened():
        print("Error: Tidak dapat mengakses kamera.")
        return
        
    print("🔍 Mode Pengenalan: Tekan 'q' untuk keluar.")
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_encodings, face_encoding)
            name, confidence = "Unknown", 0.0
            
            if True in matches:
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                
                name = known_names[best_match_index]
                confidence = 1 - face_distances[best_match_index]
            
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            info_text = f"{name} ({confidence:.2%})" if name != "Unknown" else "Unknown"
            draw_info(frame, info_text, (left, top - 10), color)
            
        cv2.imshow("Pengenalan Wajah", frame)
        if cv2.waitKey(1) == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

def delete_data():
    """Menghapus semua data wajah yang tersimpan."""
    if os.path.exists(DATA_FILE):
        os.remove(DATA_FILE)
        print("🗑️ Data wajah berhasil dihapus.")
    else:
        print("⚠️ Tidak ada data yang tersimpan.")

def main():
    while True:
        print("\n=== SISTEM PENGENALAN WAJAH ===")
        print("1. Daftarkan wajah baru")
        print("2. Mulai pengenalan wajah")
        print("3. Hapus semua data wajah")
        print("4. Keluar")
        
        choice = input("Pilih menu (1-4): ")
        if choice == '1':
            enroll_face()
        elif choice == '2':
            recognize_face()
        elif choice == '3':
            confirm = input("Yakin ingin menghapus semua data? (y/n): ")
            if confirm.lower() == 'y': delete_data()
        elif choice == '4':
            print("Terima kasih!")
            break
        else:
            print("❌ Pilihan tidak valid.")

if __name__ == "__main__":
    main()