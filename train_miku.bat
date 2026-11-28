@echo off
cd /d D:\LoRa\kohya_ss
set PATH=%PATH%;D:\Git\cmd
call venv\Scripts\activate.bat
accelerate launch --num_cpu_threads_per_process 4 --mixed_precision=fp16 sd-scripts\train_network.py --pretrained_model_name_or_path=D:/LoRa/models/Counterfeit-V2.5_fp16.safetensors --train_data_dir=D:/LoRa/data_miku --output_dir=D:/LoRa/outputs/miku_lora --output_name=miku_px --resolution=512,512 --network_module=networks.lora --network_dim=16 --network_alpha=8 --train_batch_size=1 --gradient_accumulation_steps=4 --max_train_epochs=12 --learning_rate=1e-4 --unet_lr=1e-4 --text_encoder_lr=1e-5 --optimizer_type=AdamW8bit --lr_scheduler=cosine --lr_warmup_steps=50 --mixed_precision=fp16 --gradient_checkpointing --save_every_n_epochs=2 --save_model_as=safetensors --save_precision=fp16 --seed=42 --sdpa --cache_latents --caption_extension=.txt --max_data_loader_n_workers=2 --persistent_data_loader_workers --clip_skip=2 > D:\LoRa\logs\miku_lora_train.log 2>&1
echo EXITCODE=%errorlevel% >> D:\LoRa\logs\miku_lora_train.log
