# 通用数据集

# HDTF
python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/1通用数据/HDTF  --output /home/data/sdb/基座模型数据集/1通用数据/HDTF_cleaned --workers 16 --split 

# CNC-AV
python process_video_dataset_robust.py --input  /home/data/sdd/mental/CNC-AV/videos  --output /home/data/sdd/mental/CNC-AV/face_videos --workers 8 

# 情绪数据集

# CREMA-D
python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/2情绪数据集/CREMA-D/videos/ \
    --output /home/data/sdb/基座模型数据集/2情绪数据集/CREMA-D/face_videos \
    --workers 8

# EmotionTalk
python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/2情绪数据集/EmotionTalk/videos/ \
    --output /home/data/sdb/基座模型数据集/2情绪数据集/EmotionTalk/face_videos \
    --workers 8

#  IEMOCAP
python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/2情绪数据集/IEMOCAP/videos/ \
    --output /home/data/sdb/基座模型数据集/2情绪数据集/IEMOCAP/face_videos \
    --workers 8
    
# RAVDESS
python process_video_dataset_robust.py \
    --input /home/data/sdb/基座模型数据集/2情绪数据集/RAVDESS/videos \
    --output /home/data/sdb/基座模型数据集/2情绪数据集/RAVDESS/face_videos \
    --workers 8

# MER2023
python process_video_dataset_robust.py \
    --input /home/data/sdc/MER/MER2023/videos \
    --output /home/data/sdc/MER/MER2023/face_videos \
    --workers 8

# MER2024
python process_video_dataset_robust.py \
    --input /home/data/sdc/MER/MER2024/videos \
    --output /home/data/sdc/MER/MER2024/face_videos \
    --workers 8

# MER2025
python process_video_dataset_robust.py \
    --input /home/data/sdc/MER/MER2025/videos \
    --output /home/data/sdc/MER/MER2025/face_videos \
    --workers 8

# MER2026
python process_video_dataset_robust.py \
    --input /home/data/sdc/MER/MER2026/videos \
    --output /home/data/sdc/MER/MER2026/face_videos \
    --workers 8

    
python process_video_dataset_robust.py --input  ./faileds  --output ./failedsout --workers 8 --split 



# 心理数据集
python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/3心理数据集/完整数据/五冶医院  --output /home/data/sdb/基座模型数据集/3心理数据集/临床数据集-split/五冶医院 --workers 8 --split 
python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/3心理数据集/完整数据/门诊  --output /home/data/sdb/基座模型数据集/3心理数据集/临床数据集-split/门诊 --workers 8 --split 

python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/3心理数据集/完整数据/健康  --output /home/data/sdb/基座模型数据集/3心理数据集/临床数据集-split/健康 --workers 8 --split 
python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/3心理数据集/完整数据/自杀  --output /home/data/sdb/基座模型数据集/3心理数据集/临床数据集-split/自杀 --workers 8 --split

python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/3心理数据集/完整数据/戒毒所  --output /home/data/sdb/基座模型数据集/3心理数据集/临床数据集-split/戒毒所 --workers 8 --split 
python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/3心理数据集/完整数据/健康251024  --output /home/data/sdb/基座模型数据集/3心理数据集/临床数据集-split/健康251024 --workers 8 --split 
python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/3心理数据集/完整数据/康复所  --output /home/data/sdb/基座模型数据集/3心理数据集/临床数据集-split/康复所 --workers 8 --split 

python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/3心理数据集/AVEC2014/videos  --output /home/data/sdb/基座模型数据集/3心理数据集/AVEC2014/face_videos --workers 8 --audio --mullin

python process_video_dataset_robust.py --input  /home/data/sdb/基座模型数据集/3心理数据集/Androids-Corpus/interview  --output /home/data/sdb/基座模型数据集/3心理数据集/Androids-Corpus/interview-split --workers 8 --audio --mullin