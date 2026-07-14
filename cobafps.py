import cv2
vidcap = cv2.VideoCapture('highway.mp4')
success, image = vidcap.read()
fps = vidcap.get(cv2.CAP_PROP_FPS)
totalframes = vidcap.get(cv2.CAP_PROP_FRAME_COUNT)
frame2skip = 5
outputframe = int(totalframes / frame2skip)
print('Video FPS rate is {}'.format(fps))
print('You will get {} frames in total'.format(outputframe))
while success:
    frameId = int(vidcap.get(cv2.CAP_PROP_POS_FRAMES))
    if frameId % frame2skip == 0:
        cv2.imwrite(f'frame_{frameId}.jpg', image)
        print(f'Export frame {frameId}')
    success, image = vidcap.read()
vidcap.release()
print("Extraction completed!")