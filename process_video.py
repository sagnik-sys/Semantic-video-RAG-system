#Converts the videos to mp3
import os
import subprocess

mp3_fname=1
files=os.listdir("Videos")
for file in files:
   subprocess.run(["ffmpeg", "-i", f"Videos/{file}", f"Audios/{mp3_fname}.mp3"])
   mp3_fname=mp3_fname+1