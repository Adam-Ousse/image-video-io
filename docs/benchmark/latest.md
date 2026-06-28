# Latest Benchmark Results

Source CSV: `results/benchmark.csv`

## Mask Throughput

![Mask throughput](masks_mpx_per_sec.svg)

## Mask Worker Scaling

![Mask thread scaling line plot](masks_threads_line_workers_1_2_4_8.svg)

![Mask process scaling line plot](masks_processes_line_workers_1_2_4_8.svg)

![Mask thread scaling](masks_threads_scaling.svg)

![Mask process scaling](masks_processes_scaling.svg)

| Rank | Backend | Device | Concurrency | Workers | Seconds | Items/s | MP/s |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | torchvision_png | cpu | threads | 8 | 0.0947 | 1626.91 | 757.73 |
| 2 | pil_numpy_cuda_transfer | cuda | threads | 8 | 0.1078 | 1428.29 | 665.22 |
| 3 | opencv | cpu | threads | 8 | 0.1139 | 1351.57 | 629.49 |
| 4 | torchvision_png_cuda_transfer | cuda | threads | 8 | 0.1159 | 1329.05 | 619.01 |
| 5 | opencv_cuda_transfer | cuda | threads | 8 | 0.1180 | 1305.31 | 607.95 |
| 6 | pil_numpy | cpu | threads | 8 | 0.1256 | 1226.10 | 571.06 |
| 7 | pil_numpy_cuda_transfer | cuda | threads | 4 | 0.1310 | 1175.66 | 547.56 |
| 8 | pil_numpy | cpu | threads | 4 | 0.1566 | 983.59 | 458.11 |
| 9 | torchvision_png | cpu | threads | 4 | 0.1764 | 872.96 | 406.58 |
| 10 | opencv | cpu | threads | 4 | 0.1996 | 771.38 | 359.27 |

## Video Throughput

![Video throughput](video_mpx_per_sec.svg)

| Rank | Backend | Device | Concurrency | Workers | Seconds | Items/s | MP/s |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | torchcodec_cuda | cuda | serial | 1 | 1.2026 | 641.94 | 1331.14 |
| 2 | decord_cpu | cpu | serial | 1 | 2.1188 | 364.36 | 755.53 |
| 3 | opencv_video_capture | cpu | serial | 1 | 3.9371 | 196.08 | 406.60 |
| 4 | ffmpeg_raw_pipe | cpu | serial | 1 | 5.5734 | 138.52 | 287.23 |
| 5 | ffmpeg_h264_cuvid_raw_pipe | cuda | serial | 1 | 5.6869 | 135.75 | 281.49 |
| 6 | torchcodec_cpu | cpu | serial | 1 | 6.6794 | 115.58 | 239.67 |
| 7 | pyav | cpu | serial | 1 | 11.8567 | 65.11 | 135.01 |

## Backend Status

| Workload | Status | Count |
| --- | --- | ---: |
| masks | ok | 47 |
| video | error | 1 |
| video | ok | 7 |
| video | skipped | 1 |

## Unavailable Or Error Backends

| Workload | Backend | Status | Message |
| --- | --- | --- | --- |
| video | torchvision_read_video | skipped | torchvision.io.read_video is not available in this torchvision build |
| video | decord_gpu | error | DECORDError: [23:48:33] D:\a\decord\decord\src\video\video_reader.cc:167: CUDA not enabled. Requested context GPU(0). |
