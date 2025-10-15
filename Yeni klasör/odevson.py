import cv2 as cv
import numpy as np

weights = "yolov4.weights"
cfg = "yolov4.cfg"
names= "coco.names"


with open(names, 'r') as f :
    classes = [line.strip() for line in f.readlines()]
    

capture = cv.VideoCapture('gemi.mp4')

fourcc = cv.VideoWriter_fourcc(*'XVID')
out = cv.VideoWriter('video.avi', fourcc, 30.0,
                   (int(capture.get(3)), int(capture.get(4))))


net = cv.dnn.readNet(weights, cfg)


while True:
    isTrue, frame= capture.read ()

    if not isTrue:
        break
    blob = cv.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)

    layer_names = net.getUnconnectedOutLayersNames()
    outputs = net.forward(layer_names)

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > 0.5 and classes[class_id] == "boat":
                center_x = int(detection[0] * frame.shape[1])
                center_y = int(detection[1] * frame.shape[0])
                w = int(detection[2] * frame.shape[1])
                h = int(detection[3] * frame.shape[0])
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

    baslangicnoktasi = (50, 50)
    bitisnoktasi = ( int((center_x/5)) , int((center_y/5)))

    cv.rectangle(frame, (x,y),(x+w,y+h),(0,0,250),thickness=4)
    cv.arrowedLine(frame, baslangicnoktasi, bitisnoktasi, (0,0,250), thickness=8, tipLength=0.2)


   

    cv.imshow('Video',frame)
   

    if cv.waitKey(20) & 0xFF==ord('d'):
       break

capture.release()
cv.destroyAllWindows()

