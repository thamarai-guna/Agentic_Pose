import cv2
import mediapipe as mp
import os
from datetime import datetime

from coach.compat import ensure_mediapipe_solutions
from coach.features import AngleSmoother, calculate_features, extract_points, points_to_pixels
from coach.intake import create_user_profile
from coach.inference import PostureClassifier
from coach.recommendation import recommend_plan
from coach.safety import SafetyMonitor
from coach.session import RepCounter
from coach.storage import SessionLogger
from coach.visualization import draw_feedback
from coach.voice import VoiceCoach


DEFAULT_INJURY = "knee_pain"
DEFAULT_PAIN_LEVEL = 3


def _short_text(text, limit=72):
    if not text:
        return ""
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _draw_status_text(frame, text, y, color, scale=0.6, thickness=2):
    cv2.putText(
        frame,
        text,
        (24, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
    )


def main():
    ensure_mediapipe_solutions(mp)

    selected_injury = os.getenv("AGENTICPOSE_INJURY", DEFAULT_INJURY)
    selected_pain = int(os.getenv("AGENTICPOSE_PAIN_LEVEL", str(DEFAULT_PAIN_LEVEL)))

    profile = create_user_profile(selected_injury, selected_pain)
    plan = recommend_plan(profile)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = SessionLogger("logs/session_{}.jsonl".format(timestamp))
    voice = VoiceCoach()

    def speak(text, key, priority=5, cooldown_s=3.0, event_name=None, extra=None):
        spoke = voice.enqueue(text=text, key=key, priority=priority, cooldown_s=cooldown_s)
        if spoke:
            payload = {
                "event_name": event_name or key,
                "text": text,
                "priority": priority,
                "cooldown_s": cooldown_s,
            }
            if extra:
                payload.update(extra)
            logger.log_event("voice_prompt", payload)
        return spoke

    model = PostureClassifier("posture_model.pkl")
    smoother = AngleSmoother(alpha=0.7)
    counter = RepCounter(target_reps=plan.target_reps, total_sets=plan.total_sets)
    safety = SafetyMonitor(profile)

    logger.log_event(
        "session_start",
        {
            "injury": profile.injury,
            "pain_level": profile.pain_level,
            "exercise_name": plan.exercise_name,
            "target_reps": plan.target_reps,
            "total_sets": plan.total_sets,
            "rest_seconds": plan.rest_seconds,
        },
    )
    logger.log_agent_decision(
        "exercise_recommendation",
        {
            "exercise_name": plan.exercise_name,
            "decision_reason": plan.decision_reason,
            "coaching_focus": plan.coaching_focus,
            "caution": plan.caution,
        },
    )
    speak(
        text=voice.policy.render("session_start", exercise_name=plan.exercise_name.replace("_", " ")),
        key="session_start",
        priority=2,
        cooldown_s=30,
        event_name="session_start",
    )

    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    pose = mp_pose.Pose()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera. Check permissions and close other camera apps.")

    previous_label = None
    previous_reps = 0
    previous_set = 1
    previous_safety_signature = None
    session_completion_logged = False
    safety_message = ""
    frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_index += 1

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            points = extract_points(results.pose_landmarks.landmark)
            pixels = points_to_pixels(points, width, height)

            features = calculate_features(points)
            features = smoother.apply(features)

            counter.update(features.knee_angle)
            status = counter.status()

            prediction = model.predict_with_details(features)
            draw_feedback(frame, pixels, prediction)

            safety_decision = safety.evaluate(has_landmarks=True, features=features, prediction=prediction)
            if safety_decision.level != "ok":
                safety_message = safety_decision.reason
                safety_signature = (safety_decision.level, safety_decision.reason)
                if safety_signature != previous_safety_signature:
                    logger.log_event(
                        "safety_event",
                        {
                            "level": safety_decision.level,
                            "reason": safety_decision.reason,
                            "angles": prediction["angles"],
                            "posture_score": prediction["posture_score"],
                        },
                    )
                    previous_safety_signature = safety_signature
                speak(
                    text=voice.policy.render("safety_{}".format(safety_decision.level)) or safety_decision.reason,
                    key="safety_{}".format(safety_decision.level),
                    priority=0 if safety_decision.should_stop else 1,
                    cooldown_s=4,
                    event_name="safety_{}".format(safety_decision.level),
                    extra={"safety_level": safety_decision.level},
                )
                if safety_decision.should_stop:
                    cv2.putText(
                        frame,
                        "SAFETY STOP: {}".format(safety_decision.reason),
                        (30, 285),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow("FitGuide AI Coach", frame)
                    cv2.waitKey(1500)
                    break
            else:
                safety_message = ""
                previous_safety_signature = None

            if prediction["label"] != previous_label:
                logger.log_agent_decision(
                    "posture_label_update",
                    {
                        "label": prediction["label"],
                        "reason": prediction["reason"],
                        "confidence": prediction["confidence"],
                        "posture_score": prediction["posture_score"],
                    },
                )
                previous_label = prediction["label"]

            if status.reps_in_set > previous_reps:
                logger.log_event(
                    "rep_completed",
                    {
                        "current_set": status.current_set,
                        "reps_in_set": status.reps_in_set,
                    },
                )
                speak(
                    text=voice.policy.render("rep_completed", rep=status.reps_in_set),
                    key="rep_progress",
                    priority=3,
                    cooldown_s=1.2,
                    event_name="rep_completed",
                    extra={"rep": status.reps_in_set, "set": status.current_set},
                )
                previous_reps = status.reps_in_set

            if status.current_set != previous_set:
                logger.log_event(
                    "set_changed",
                    {
                        "new_set": status.current_set,
                        "total_sets": status.total_sets,
                    },
                )
                speak(
                    text=voice.policy.render("set_started", set_number=status.current_set),
                    key="set_start",
                    priority=2,
                    cooldown_s=2.0,
                    event_name="set_started",
                    extra={"set": status.current_set},
                )
                previous_set = status.current_set
                previous_reps = status.reps_in_set

            if frame_index % 15 == 0:
                logger.log_event(
                    "telemetry",
                    {
                        "set": status.current_set,
                        "total_sets": status.total_sets,
                        "reps": status.reps_in_set,
                        "target_reps": status.target_reps,
                        "phase": status.phase,
                        "completed": status.completed,
                        "prediction_label": prediction["label"],
                        "posture_score": prediction["posture_score"],
                        "confidence": prediction["confidence"],
                        "safety_level": safety_decision.level,
                        "safety_reason": safety_decision.reason,
                    },
                )

            overlay_color = (255, 255, 255)
            if safety_decision.level == "warn":
                overlay_color = (0, 215, 255)
            elif safety_decision.level == "pause":
                overlay_color = (0, 165, 255)
            elif safety_decision.level == "stop":
                overlay_color = (0, 0, 255)

            _draw_status_text(
                frame,
                "{} | Set {}/{} | Rep {}/{}".format(
                    plan.exercise_name.replace("_", " "),
                    status.current_set,
                    status.total_sets,
                    status.reps_in_set,
                    status.target_reps,
                ),
                84,
                overlay_color,
                scale=0.7,
                thickness=2,
            )
            _draw_status_text(
                frame,
                "Cue: {}".format(_short_text(plan.coaching_focus, 64)),
                112,
                (190, 245, 190),
                scale=0.58,
                thickness=1,
            )
            confidence_text = "n/a"
            if prediction["confidence"] is not None:
                confidence_text = "{:.0f}%".format(prediction["confidence"] * 100)

            if safety_message:
                _draw_status_text(frame, "Safety: {}".format(_short_text(safety_message, 60)), 140, (0, 180, 255), scale=0.58, thickness=1)

            _draw_status_text(
                frame,
                "{} | Score {:.0f} | Conf {}".format(
                    prediction["label"],
                    prediction["posture_score"],
                    confidence_text,
                ),
                168,
                (255, 255, 180),
                scale=0.55,
                thickness=1,
            )

            if status.completed:
                if not session_completion_logged:
                    logger.log_event(
                        "session_completed",
                        {
                            "exercise_name": plan.exercise_name,
                            "sets_completed": status.total_sets,
                            "target_reps": status.target_reps,
                        },
                    )
                    speak(
                        text=voice.policy.render("session_completed"),
                        key="session_completed",
                        priority=1,
                        cooldown_s=60,
                        event_name="session_completed",
                    )
                    session_completion_logged = True
                _draw_status_text(frame, "Session completed! Great work.", 202, (0, 255, 0), scale=0.72, thickness=2)
        else:
            safety_decision = safety.evaluate(has_landmarks=False)
            if safety_decision.level == "pause":
                safety_message = safety_decision.reason
                speak(
                    text=voice.policy.render("safety_pause") or safety_decision.reason,
                    key="missing_landmarks",
                    priority=1,
                    cooldown_s=6,
                    event_name="safety_pause",
                )
                safety_signature = (safety_decision.level, safety_decision.reason)
                if safety_signature != previous_safety_signature:
                    logger.log_event(
                        "safety_event",
                        {
                            "level": safety_decision.level,
                            "reason": safety_decision.reason,
                        },
                    )
                    previous_safety_signature = safety_signature
            else:
                safety_message = ""
                previous_safety_signature = None

            _draw_status_text(frame, "No person detected", 56, (0, 0, 255), scale=0.9, thickness=2)
            if safety_message:
                _draw_status_text(frame, "Safety: {}".format(_short_text(safety_message, 60)), 84, (0, 180, 255), scale=0.58, thickness=1)

        cv2.imshow("FitGuide AI Coach", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    logger.log_event(
        "session_end",
        {
            "exercise_name": plan.exercise_name,
            "completed": counter.status().completed,
            "final_set": counter.status().current_set,
            "final_reps": counter.status().reps_in_set,
        },
    )

    voice.shutdown()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()