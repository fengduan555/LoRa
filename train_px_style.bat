@echo off
cd /d D:\LoRa\kohya_ss
set PATH=%PATH%;D:\Git\cmd
if not exist D:\LoRa\outputs\px_style_lora mkdir D:\LoRa\outputs\px_style_lora
call venv\Scripts\activate.bat
accelerate launch --num_cpu_threads_per_process 4 --mixed_precision=fp16 sd-scripts\train_network.py --pretrained_model_name_or_path=D:/LoRa/models/Counterfeit-V2.5_fp16.safetensors --train_data_dir=D:/LoRa/data_px_style --output_dir=D:/LoRa/outputs/px_style_lora --output_name=px_style --resolution=512,512 --enable_bucket --min_bucket_reso=256 --max_bucket_reso=640 --bucket_reso_steps=64 --network_module=networks.lora --network_dim=16 --network_alpha=8 --train_batch_size=1 --gradient_accumulation_steps=4 --max_train_epochs=10 --learning_rate=1e-4 --unet_lr=1e-4 --text_encoder_lr=1e-5 --optimizer_type=AdamW8bit --lr_scheduler=cosine --lr_warmup_steps=40 --mixed_precision=fp16 --gradient_checkpointing --save_every_n_epochs=2 --save_model_as=safetensors --save_precision=fp16 --seed=42 --sdpa --cache_latents --min_snr_gamma=5 --noise_offset=0.03 --caption_extension=.txt --shuffle_caption --keep_tokens=1 --max_data_loader_n_workers=2 --persistent_data_loader_workers --clip_skip=2
pause