lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=$ROBOT_ARM \
    --robot.id=follower_arm \
    --robot.cameras="{
    "cam_left": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30},
    "cam_right": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30},
    "cam_wrist": {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30},
}" \
    --teleop.type=so101_leader \
    --teleop.port=$LEADER_ARM \
    --teleop.id=leader_arm \
    --display_data=true


lerobot-record \
    --robot.type=so101_follower \
    --robot.port=$ROBOT_ARM \
    --robot.id=follower_arm \
    --robot.cameras="{
    "cam_left": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30},
    "cam_right": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30},
    "cam_gripper": {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30},
}" \
    --teleop.type=so101_leader \
    --teleop.port=$LEADER_ARM \
    --teleop.id=leader_arm \
    --display_data=true \
    --dataset.repo_id=${HF_USER}/pick_marker \
    --dataset.num_episodes=20 \
    --dataset.single_task="Grab the marker and place it in the container" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2 \
--dataset.reset_time_s=20


lerobot-record \
    --robot.type=so101_follower \
    --robot.port=$ROBOT_ARM \
    --robot.id=follower_arm \
    --robot.cameras="{
    "cam_left": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30},
    "cam_right": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30},
    "cam_gripper": {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30},
}" \
    --teleop.type=so101_leader \
    --teleop.port=$LEADER_ARM \
    --teleop.id=leader_arm \
    --display_data=true \
    --dataset.repo_id=${HF_USER}/pick_marker \
    --dataset.num_episodes=20 \
    --dataset.single_task="Grab the marker and place it in the container" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2 \
    --dataset.reset_time_s=20 \
    --dataset.repo_id=szymmon/pick_marker_20261124_175335 \
    --dataset.root=/Users/szymon/.cache/huggingface/lerobot/szymmon/pick_marker_20261124_175335 \
    --resume=true


# Held out training

lerobot-train \
  --dataset.repo_id=szymmon/pick_marker_20261124_175335_held_out_training \
  --policy.type=act \
  --output_dir=outputs/train/act_so101_marker_held_out \
  --job_name=act_so101_marker_held_out \
  --policy.device=cuda \
  --policy.repo_id=szymmon/act_so101_marker_held_out \
  --batch_size=32 \
  --steps=18000 \
  --save_freq=3000 \
  --num_workers=8 \
  --log_freq=100 \
  --dataset.eval_split=0.1 \
  --eval_steps=1000 \
  --wandb.enable=true


lerobot-rollout \
    --robot.type=so101_follower \
    --robot.port=$ROBOT_ARM \
    --robot.id=follower_arm \
    --robot.cameras="{
    "cam_left": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30},
    "cam_right": {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30},
    "cam_gripper": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30},
}" \
  --policy.path=szymmon/act_so101_marker_held_out \
  --task="Grab the marker and place it in the container" \
  --duration=60

