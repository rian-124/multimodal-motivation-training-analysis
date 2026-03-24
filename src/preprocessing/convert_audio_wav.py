import os
from pydub import AudioSegment


def convert_audio_to_wav(input_folder, output_folder):

    os.makedirs(output_folder, exist_ok=True)

    supported_formats = [".m4a",".mpeg",".mp3",".wav",".mp4",".aac",".ogg",".flac"]

    for file in os.listdir(input_folder):

        ext = os.path.splitext(file)[1].lower()

        if ext in supported_formats:

            input_path = os.path.join(input_folder, file)

            try:

                audio = AudioSegment.from_file(input_path)

                new_name = os.path.splitext(file)[0] + ".wav"

                output_path = os.path.join(output_folder, new_name)

                audio.export(output_path, format="wav")

                print("Converted:", file)

            except Exception as e:

                print("Gagal convert:", file)
                print(e)

    print("Semua audio selesai dikonversi")