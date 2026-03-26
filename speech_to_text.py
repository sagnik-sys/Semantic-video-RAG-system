# Converting speech to text

import whisper

model = whisper.load_model("medium")

result=model.transcribe(audio= "Audeos/1.mp3",
                        language="hi",
                        task= "translate"
                        )

print(result["text"])