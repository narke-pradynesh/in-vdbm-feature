import cv2

def visualize_scores(frame, scores, yolo_results=None):
    """
    Overlays detection scores and YOLO bounding boxes on the frame.
    Dashboard shows breeding possibility (no container/type labels).
    """
    # 1. Start with YOLO bounding boxes if available
    if yolo_results is not None:
        frame = yolo_results.plot(img=frame, conf=True)

    # 2. Add our custom scores dashboard
    if isinstance(scores, dict):
        breeding_possible = bool(scores.get("breeding_possible", 0))
        breeding_objects = scores.get("breeding_objects", "None")
        breeding_text = "YES" if breeding_possible else "NO"

        text_lines = [
            f"Water: {scores.get('water', 0.0):.2f}",
            f"Forest: {scores.get('vegetation', 0.0):.2f}",
            f"Shadow: {scores.get('shadow', 0.0):.2f}",
            f"Breeding possibility: {breeding_text}",
        ]
        if breeding_possible and breeding_objects and breeding_objects != "None":
            text_lines.append(f"Breeding objects: {breeding_objects}")
    else:
        # Assuming list order: Water, Veg, Shadow (no breeding fields available)
        text_lines = [
            f"Water: {scores[0]:.2f}",
            f"Forest: {scores[1]:.2f}",
            f"Shadow: {scores[2]:.2f}"
        ]

    # Draw semi-transparent background for readability
    overlay = frame.copy()
    # Background height adapts to number of lines.
    bg_h = 15 + (len(text_lines) * 30)
    cv2.rectangle(overlay, (5, 5), (650, 5 + bg_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    y_offset = 30
    for line in text_lines:
        cv2.putText(frame, line, (15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 30

    return frame
