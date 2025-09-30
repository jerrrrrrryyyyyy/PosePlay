import cv2            
import pyautogui       
from time import time  
from math import hypot 
import mediapipe as mp 
import matplotlib.pyplot as plt

mp_pose = mp.solutions.pose # Get the pose module from mediapipe solutions.
pose_image = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5, model_complexity=1) # Initialize MediaPipe Pose for static images with specific parameters.
pose_video = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.7, model_complexity=1,min_tracking_confidence=0.7) # Initialize MediaPipe Pose for video/live feed with specific parameters.
mp_drawing = mp.solutions.drawing_utils # Get the drawing utilities module from mediapipe solutions.

def detectPose(image, pose, draw=False, display=False): # Define a function to perform pose detection.
    '''
    This function performs the pose detection on the most prominent person in an image.
    Args:
        image:   The input image with a prominent person whose pose landmarks needs to be detected.
        pose:    The pose function required to perform the pose detection.
        draw:    A boolean value that is if set to true the function draw pose landmarks on the output image. 
        display: A boolean value that is if set to true the function displays the original input image, and the 
                 resultant image and returns nothing.
    Returns:
        output_image: The input image with the detected pose landmarks drawn if it was specified.
        results:      The output of the pose landmarks detection on the input image.
    '''

    output_image = image.copy() # Create a copy of the input image.
    imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Convert the BGR image to RGB.
    results = pose.process(imageRGB) # Process the RGB image to detect pose landmarks.
    if results.pose_landmarks and draw: # If landmarks are detected and drawing is enabled.
    
        # Draw Pose Landmarks on the output image.
        mp_drawing.draw_landmarks(image=output_image, landmark_list=results.pose_landmarks, # Draw the detected landmarks and connections.
                                 connections=mp_pose.POSE_CONNECTIONS,
                                 landmark_drawing_spec=mp_drawing.DrawingSpec(color=(255,255,255),thickness=3, circle_radius=3),
                                 connection_drawing_spec=mp_drawing.DrawingSpec(color=(49,125,237),thickness=2, circle_radius=2))

    if display: # Check if display is enabled.

        plt.figure(figsize=[22,22]) # Create a figure for plotting.
        plt.subplot(121);plt.imshow(image[:,:,::-1]);plt.title("Original Image");plt.axis('off'); # Display the original image (converted back to RGB for matplotlib).
        plt.subplot(122);plt.imshow(output_image[:,:,::-1]);plt.title("Output Image");plt.axis('off'); # Display the output image with landmarks (converted to RGB).
        
    else:
        return output_image, results # Return the output image and the detection results.

def checkHandsJoined(image, results, draw=False, display=False): # Define a function to check if hands are joined.
    '''
    This function checks whether the hands of the person are joined or not in an image.
    Args:
        image:   The input image with a prominent person whose hands status (joined or not) needs to be classified.
        results: The output of the pose landmarks detection on the input image.
        draw:    A boolean value that is if set to true the function writes the hands status & distance on the output image. 
        display: A boolean value that is if set to true the function displays the resultant image and returns nothing.
    Returns:
        output_image: The same input image but with the classified hands status written, if it was specified.
        hand_status:  The classified status of the hands whether they are joined or not.
    '''
    
    height, width, _ = image.shape # Get image dimensions.
    output_image = image.copy() # Create a copy of the input image.
    
    # Get the left wrist landmark x and y coordinates.
    left_wrist_landmark = (results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST].x * width,results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST].y * height) # Calculate the absolute x and y coordinates for the left wrist.
                           
    # Get the right wrist landmark x and y coordinates.
    right_wrist_landmark = (results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST].x * width,results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST].y * height)# Calculate the absolute x and y coordinates for the right wrist.
                        
    # Calculate the euclidean distance between the left and right wrist.
    euclidean_distance = int(hypot(left_wrist_landmark[0] - right_wrist_landmark[0],left_wrist_landmark[1] - right_wrist_landmark[1])) # Calculate the Euclidean distance between the wrists.

    # Compare the distance between the wrists with a appropriate threshold to check if both hands are joined.
    if euclidean_distance < 130: # Check if the distance is below the threshold for "joined".
        
        hand_status = 'Hands Joined'# Set the hands status to joined.
        color = (0, 255, 0) # Set text color to green.

    else:
        hand_status = 'Hands Not Joined' # Set the hands status to not joined.
        color = (0, 0, 255) # Set text color to red.

    if draw: # Check if drawing text is enabled.
        cv2.putText(output_image, hand_status, (10, 30), cv2.FONT_HERSHEY_PLAIN, 2, color, 3) # Put text on the image.
        cv2.putText(output_image, f'Distance: {euclidean_distance}', (10, 70), # Write the the distance between the wrists on the image.
                     cv2.FONT_HERSHEY_PLAIN, 2, color, 3)
        
    if display: # Check if display is enabled.
        plt.figure(figsize=[10,10]) # Create a figure for plotting.
        plt.imshow(output_image[:,:,::-1]);plt.title("Output Image");plt.axis('off') # Display the output image (converted to RGB).
    else: 
        return output_image, hand_status # Return the image and the status.

def checkLeftRight(image, results, draw=False, display=False): # Define a function to check horizontal position.
    '''
    This function finds the horizontal position (left, center, right) of the person in an image.
    Args:
        image:   The input image with a prominent person whose the horizontal position needs to be found.
        results: The output of the pose landmarks detection on the input image.
        draw:    A boolean value that is if set to true the function writes the horizontal position on the output image. 
        display: A boolean value that is if set to true the function displays the resultant image and returns nothing.
    Returns:
        output_image:    The same input image but with the horizontal position written, if it was specified.
        horizontal_position:   The horizontal position (left, center, right) of the person in the input image.
    '''
    horizontal_position = None # Initialize position variable.
    height, width, _ = image.shape # Get the height and width of the image.
    output_image = image.copy() # Create a copy of the input image.
    
     # Note: MediaPipe landmarks are mirrored in selfie mode, so RIGHT_SHOULDER corresponds to the person's right shoulder in the mirrored image, which is on the left side of the screen.
     
    left_x = int(results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER].x * width) # Get absolute x-coord of right shoulder.
    right_x = int(results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER].x * width) # Get absolute x-coord of left shoulder.
    if (right_x <= width//2 and left_x <= width//2): # Check if both shoulders are in the left half of the image.
        horizontal_position = 'Left' # Set position.
    elif (right_x >= width//2 and left_x >= width//2): # Check if both shoulders are in the right half of the image.
        horizontal_position = 'Right' # Set position.
    
    elif (right_x >= width//2 and left_x <= width//2): # Check if one shoulder is on each side of the center line.
        horizontal_position = 'Center' # Set position.
        
    if draw:  # Check if the person's horizontal position and a line at the center of the image is specified to be drawn.
        cv2.putText(output_image, horizontal_position, (5, height - 10), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 3) # Write the horizontal position of the person on the image. 
        cv2.line(output_image, (width//2, 0), (width//2, height), (255, 255, 255), 2) # Draw a vertical center line.

    if display: # Check if display is enabled.
        plt.figure(figsize=[10,10]) # Create a figure for plotting.
        plt.imshow(output_image[:,:,::-1]);plt.title("Output Image");plt.axis('off'); # Display the output image (converted to RGB).
    else:
        return output_image, horizontal_position # Return the image and the position.

def checkJumpCrouch(image, results, MID_Y=250, draw=False, display=False): # Define a function to check vertical posture.
    '''
    This function checks the posture (Jumping, Crouching or Standing) of the person in an image.
    Args:
        image:   The input image with a prominent person whose the posture needs to be checked.
        results: The output of the pose landmarks detection on the input image.
        MID_Y:   The intial center y-coordinate of both shoulders landmarks of the person recorded during starting
                 the game. This will give the idea of the person's height when he is standing straight.
        draw:    A boolean value that if, set to true the function writes the posture on the output image. 
        display: A boolean value that if, set to true the function displays the resultant image and returns nothing.
    Returns:,
        output_image: The input image with the person's posture written, if it was specified.
        posture:      The posture (Jumping, Crouching or Standing) of the person in an image.
    '''
    
    height, width, _ = image.shape # Get the height and width of the image.
    output_image = image.copy() # Create a copy of the input image.
    
    left_y = int(results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER].y * height) # Get absolute y-coord of right shoulder.
    right_y = int(results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER].y * height) # Get absolute y-coord of left shoulder.
    actual_mid_y = abs(right_y + left_y) // 2 # Calculate the y-coordinate of the mid-point of both shoulders.
    
    # Calculate the upper and lower bounds of the threshold.
    lower_bound = MID_Y-15 # Set the lower bound for standing.
    upper_bound = MID_Y+100 # Set the upper bound for standing.
    
    if (actual_mid_y < lower_bound): # If shoulders moved up (smaller y-coordinate).
        posture = 'Jumping' # Set posture to 'Jumping'.
    elif (actual_mid_y > upper_bound): # If shoulders moved down (larger y-coordinate).
        posture = 'Crouching' # Set posture to 'Crouching'.
    else:
        posture = 'Standing' # Set posture to 'Standing'.
        
    if draw: # Check if drawing is enabled.
        cv2.putText(output_image, posture, (5, height - 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 3) # Write the posture of the person on the image. 
        cv2.line(output_image, (0, MID_Y),(width, MID_Y),(255, 255, 255), 2) # Draw a line at the intial center y-coordinate of the person (threshold).
        
    if display: # Check if display is enabled.
        plt.figure(figsize=[10,10]) # Create a figure for plotting.
        plt.imshow(output_image[:,:,::-1]);plt.title("Output Image");plt.axis('off'); # Display the output image (converted to RGB).

    else:
        return output_image, posture # Return the image and the posture.

# Initialize the VideoCapture object to read from the webcam.
camera_video = cv2.VideoCapture(0) # Open the default webcam (index 0).
camera_video.set(3,1280) # Set the width of the frame to 1280.
camera_video.set(4,960) # Set the height of the frame to 960.

cv2.namedWindow('PosePlay', cv2.WINDOW_NORMAL) # Create a resizable window.
time1 = 0 # Initialize time variable for FPS calculation.
game_started = False # Boolean flag to store the state of the game (started or not).

# Initialize a variable to store the index of the current horizontal position of the person.
x_pos_index = 1 # 0: Left, 1: Center, 2: Right.
# Initialize a variable to store the index of the current vertical posture of the person.
y_pos_index = 1 # 0: Crouch, 1: Stand, 2: Jump.
MID_Y = None # Variable to store the baseline y-coordinate for vertical movement detection.
counter = 0 # Counter to store count of the number of consecutive frames with person's hands joined.
num_of_frames = 10 # Required consecutive frames for hands joined.

# Iterate until the webcam is accessed successfully.
while camera_video.isOpened(): # Start the video processing loop.
    ok, frame = camera_video.read() # Read a frame from the camera.
    
    # Check if frame is not read properly then continue to the next iteration to read the next frame.
    if not ok: # If frame reading failed.
        continue # Skip to the next iteration.

    frame = cv2.flip(frame, 1) # Flip the frame horizontally for natural (selfie-view) visualization.
    frame_height, frame_width, _ = frame.shape # Get frame dimensions.
    frame, results = detectPose(frame, pose_video, draw=game_started) # Perform the pose detection on the frame.
    
    if results.pose_landmarks: # Check if pose landmarks were successfully detected.
        if game_started: # If the game is running.
            # Commands to control the horizontal movements of the character.
            #--------------------------------------------------------------------------------------------------------------
            
            frame, horizontal_position = checkLeftRight(frame, results, draw=True) # Check horizontal position.
            if (horizontal_position=='Left' and x_pos_index!=0) or (horizontal_position=='Center' and x_pos_index==2): # Check if the person has moved to left from center or to center from right. 
                pyautogui.press('left') # Simulate pressing the left arrow key.
                x_pos_index -= 1 # Decrement position index (0: Left).
            
            elif (horizontal_position=='Right' and x_pos_index!=2) or (horizontal_position=='Center' and x_pos_index==0): # Check if the person has moved to Right from center or to center from left.
                x_pos_index += 1 # Increment position index (2: Right).
            #--------------------------------------------------------------------------------------------------------------
        
        else: # If the game is not yet started.
            cv2.putText(frame, 'JOIN BOTH HANDS TO START THE GAME.', (5, frame_height - 10), cv2.FONT_HERSHEY_PLAIN, # Display prompt to start.
                        2, (0, 255, 0), 3)
        
        # Command to Start or resume the game.
        #------------------------------------------------------------------------------------------------------------------
        
        # Check if the left and right hands are joined.
        if checkHandsJoined(frame, results)[1] == 'Hands Joined': # Check if hands are joined.

            # Increment the count of consecutive frames with +ve condition.
            counter += 1 # Increment the counter.

            # Check if the counter is equal to the required number of consecutive frames.  
            if counter == num_of_frames: # Check if hands have been joined for long enough.

                # Command to Start the game first time.
                #----------------------------------------------------------------------------------------------------------
                
                # Check if the game has not started yet.
                if not(game_started): # If this is the first time starting the game.

                    # Update the value of the variable that stores the game state.
                    game_started = True # Set game state to started.

                    # Retreive the y-coordinate of the left shoulder landmark.
                    left_y = int(results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER].y * frame_height) # Get right shoulder y-coord.

                    # Retreive the y-coordinate of the right shoulder landmark.
                    right_y = int(results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER].y * frame_height) # Get left shoulder y-coord.

                    # Calculate the intial y-coordinate of the mid-point of both shoulders of the person.
                    MID_Y = abs(right_y + left_y) // 2 # Calculate initial baseline y-coordinate.

                    # Move to 1300, 800, then click the left mouse button to start the game.
                    pyautogui.click(x=1300, y=800, button='left') # Simulate a mouse click to start the game.
                
                #----------------------------------------------------------------------------------------------------------

                # Command to resume the game after death of the character.
                #----------------------------------------------------------------------------------------------------------
                
                # Otherwise if the game has started.
                else: # If the game is already started (and likely paused after death).

                    # Press the space key.
                    pyautogui.press('space') # Simulate pressing space to resume.
                
                #----------------------------------------------------------------------------------------------------------
                
                # Update the counter value to zero.
                counter = 0 # Reset the counter.
        # Otherwise if hands are not joined.
        else:   # If hands are not joined.
            counter = 0 # Reset the counter if hands are not joined.
            
        #------------------------------------------------------------------------------------------------------------------

        # Commands to control the vertical movements of the character.
        #------------------------------------------------------------------------------------------------------------------
        
        # Check if the intial y-coordinate of the mid-point of both shoulders of the person has a value.
        if MID_Y: # Only proceed if the initial height baseline has been set.
            
            # Get posture (jumping, crouching or standing) of the person in the frame. 
            frame, posture = checkJumpCrouch(frame, results, MID_Y, draw=True) # Check vertical posture.

            if posture == 'Jumping' and y_pos_index == 1: # If person jumps from standing position.
                pyautogui.press('up') # Simulate pressing the up arrow key.
                y_pos_index += 1 # Update vertical index (2: Jump).

            elif posture == 'Crouching' and y_pos_index == 1: # If person crouches from standing position.
                pyautogui.press('down') # Simulate pressing the down arrow key.
                y_pos_index -= 1 # Update vertical index (0: Crouch).

            elif posture == 'Standing' and y_pos_index != 1: # Check if the person has stood.
                y_pos_index = 1 # Reset vertical index (1: Stand).
        #------------------------------------------------------------------------------------------------------------------
    
    else:   # Otherwise if the pose landmarks in the frame are not detected. 
        counter = 0 # Reset the hands joined counter if pose is lost.
        
    # Calculate FPS and display it on frame.
    #----------------------------------------------------------------------------------------------------------------------
    
    # Set the time for this frame to the current time.
    time2 = time() # Get the current time.
    if (time2 - time1) > 0: # Check to avoid division by zero error.
        frames_per_second = 1.0 / (time2 - time1) # Calculate FPS.
        cv2.putText(frame, 'FPS: {}'.format(int(frames_per_second)), (10, 30),cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 3) # Display FPS on the frame.
    
    # Update the previous frame time to this frame time.
    # As this frame will become previous frame in next iteration.
    time1 = time2 # Store current time for the next FPS calculation.
    #----------------------------------------------------------------------------------------------------------------------
    
    # Display the frame.            
    cv2.imshow('Subway Surfers with Pose Detection', frame) # Show the frame in the window.
    k = cv2.waitKey(1) & 0xFF  # Wait for 1ms. If a a key is pressed, retreive the ASCII code of the key.
    if(k == 27): # If the ESC key (ASCII 27) is pressed,Exit the loop.
        break 

camera_video.release() # Release the webcam resource.
cv2.destroyAllWindows() # Close all OpenCV windows.