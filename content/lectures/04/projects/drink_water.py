# Drink water reminder app
# search on google: window display notification

from plyer import notification
import pyttsx3
import time

engine = pyttsx3.init()

while True:
    message = "Hey Imran, drink some water."

    notification.notify(
        title="Drink Water 💧",
        message=message,
        timeout=10
    )

    engine.say(message)
    engine.runAndWait()

    time.sleep(10)