import cv2
from src.tracker import HeadTracker
import pygame
from src.renderer import SceneRenderer

def main():
    cap = cv2.VideoCapture(0)
    tracker = HeadTracker()

    renderer = SceneRenderer(1280, 720)


    SMOOTH_FACTOR = 0.15

    hx, hy, hz = 0.0, 0.0, 50.0

    clock = pygame.time.Clock()
    running = True

    print("running! focus on the 3D box window. esc to close.")

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
        
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1) # Keep camera mirrored
        coords = tracker.get_head_position(frame)
        
        if coords is not None:
            # We add a slight multiplier (* 1.3) to X and Y. This makes the 3D effect
            # pop out dramatically even if your webcam field of view is a bit narrow.
            target_x = coords[0] * -1.0
            target_y = coords[1] * 1.0
            target_z = coords[2] 

            hx += (target_x - hx) * SMOOTH_FACTOR
            hy += (target_y - hy) * SMOOTH_FACTOR
            hz += (target_z - hz) * SMOOTH_FACTOR

            print(f"Tracking active -> X: {hx:.1f}cm | Y: {hy:.1f}cm | Z: {hz:.1f}cm      ", end="\r")

        # 3. Render our 3D room using our calculated head positions!
        renderer.render_frame(hx, hy, hz)
        
        # Swap buffers to paint the new lines cleanly on screen
        pygame.display.flip()
        
        # Maintain a smooth lock at 60 Frames Per Second
        clock.tick(60)
    print("\n")
    cap.release()
    pygame.quit()

if __name__ == "__main__":
    main()
