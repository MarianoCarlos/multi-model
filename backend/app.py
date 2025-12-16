import cv2
from backend.inference.sign_inference import SignInference


def main():
    cap = cv2.VideoCapture(0)
    ai = SignInference()

    print("ASL system running.")
    print("Press L = LETTER MODE | W = WORD MODE | ESC = Exit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output = ai.predict(frame)

        if output:
            if output.startswith("[FINAL]"):
                print("\n🧠🧠 FINAL (GRAMMAR FIXED):",
                      output.replace("[FINAL]", "").strip())

            elif output.startswith("[SENTENCE]"):
                print("🧠 sentence:",
                      output.replace("[SENTENCE]", "").strip())

            else:
                print("Token:", output)

        cv2.imshow("ASL Translator", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("l"):
            ai.set_letter_mode()
        elif key == ord("w"):
            ai.set_word_mode()
        elif key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
