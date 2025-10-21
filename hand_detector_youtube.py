#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import mediapipe as mp
import yt_dlp


# =========================================
# 🎥 YouTube 스트림 URL 추출 함수
# =========================================
def get_youtube_stream(url):
    """
    YouTube 링크로부터 OpenCV가 재생 가능한 mp4 스트림 URL을 추출
    """
    ydl_opts = {
        'quiet': True,                     # 불필요한 로그 제거
        'format': 'best[ext=mp4]/best',    # mp4 형식 우선 선택
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        return info['url']


# ✅ YouTube 영상 주소
youtube_url = "https://youtu.be/wd6XR9Q1IM8?si=nQBHRStrq8RqxbsO"

print("🧲 YouTube 스트림 URL을 가져오는 중...")
video_stream_url = get_youtube_stream(youtube_url)
print("🔗 스트림 URL 추출 완료")


# =========================================
# 🧩 Mediapipe 초기화 (FaceMesh)
# =========================================
mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_styles    = mp.solutions.drawing_styles

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,        # 동영상 입력
    max_num_faces=2,                # 최대 얼굴 수
    refine_landmarks=True,          # 동공/입술 등 디테일 향상
    min_detection_confidence=0.5,   # 탐지 신뢰도
    min_tracking_confidence=0.5     # 추적 신뢰도
)


# =========================================
# ▶️ YouTube 영상 열기
# =========================================
cap = cv2.VideoCapture(video_stream_url)

if not cap.isOpened():
    print("❌ YouTube 영상을 열 수 없습니다.")
    exit()

print("📺 YouTube 스트림 재생 시작 - ESC를 눌러 종료합니다.")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("⚠️ 영상 스트림이 끝났거나 프레임을 읽지 못했습니다.")
        break

    # 좌우 반전 (셀카 뷰)
    image = cv2.flip(image, 1)

    # BGR → RGB 변환
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 얼굴 메쉬 검출
    result = face_mesh.process(image_rgb)

    # 😀 얼굴 랜드마크/연결선 표시
    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            # 전체 메시(테셀레이션)
            mp_drawing.draw_landmarks(
                image,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
            )
            # 윤곽선(눈/입/얼굴 외곽)
            mp_drawing.draw_landmarks(
                image,
                face_landmarks,
                mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style()
            )
            # 동공(iris)
            mp_drawing.draw_landmarks(
                image,
                face_landmarks,
                mp_face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_iris_connections_style()
            )

    # 결과 화면 표시
    cv2.imshow('😀 MediaPipe FaceMesh Detector (YouTube)', image)

    if cv2.waitKey(5) & 0xFF == 27:  # ESC
        print("👋 종료합니다.")
        break


# =========================================
# 🧹 종료 처리
# =========================================
cap.release()
cv2.destroyAllWindows()