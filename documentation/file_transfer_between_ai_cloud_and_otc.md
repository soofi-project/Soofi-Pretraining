# File transfer via the S3 buckets

## Setup

- Get added to the obs group on the OTC side via mail to soofi.support@l3s.de.
- Look up the access information via `cat /etc/passwd-s3fs` (first part is access key id, second one is secret access key).
- On the AI Cloud side, setup `~/.config/rclone/rclone.conf` with:
```
[otc-s3]
type = s3
provider = Minio
access_key_id = YOUR_KEY_ID
secret_access_key = YOUR_SECRET_KEY
region = eu-de
endpoint = obs.eu-de.otc.t-systems.com
location_constraint = eu-de
acl = private
server_side_encryption = aws:kms
sse_kms_key_id = 
```
- If not available on AI Cloud, install rclone via:
```bash
# Download rclone
wget https://downloads.rclone.org/rclone-current-linux-amd64.zip
# Create bin directory if it doesn't exist
mkdir -p ~/bin
# Unzip into bin directory
unzip -j rclone-current-linux-amd64.zip 'rclone-*-linux-amd64/*' -d ~/bin
# Add to PATH (add this to your ~/.bashrc to make it permanent)
export PATH="$HOME/bin:$PATH"
```


## Example transfer commands

### Download datasets from OTC to AI Cloud
```bash
rclone copy otc-s3:soofi/chunked_tokenized_v1 /data/pretraining/20T_ende/megatron \
  --progress \
  --contimeout 60s \
  --timeout 600s \
  --retries 10 \
  --low-level-retries 20 \
  --retries-sleep 30s \
  --s3-chunk-size 512M \
  --s3-upload-concurrency 10 \
  --transfers 10 \
  --checkers 10 \
  --multi-thread-streams 10 \
  --multi-thread-cutoff 256M \
  --stats 10s \
  --log-level INFO

rclone copy otc-s3:soofi/data/pretraining/tokenized/modalities/train_data_v1 /data/pretraining/20T_ende/modalities \
  --progress \
  --contimeout 60s \
  --timeout 600s \
  --retries 10 \
  --low-level-retries 20 \
  --retries-sleep 30s \
  --s3-chunk-size 512M \
  --s3-upload-concurrency 10 \
  --transfers 10 \
  --checkers 10 \
  --multi-thread-streams 10 \
  --multi-thread-cutoff 256M \
  --stats 10s \
  --log-level INFO

# Same transfer in a detachable screen session with a log file
screen -S otc-modalities-download -dm bash -lc '
  rclone copy otc-s3:soofi/data/pretraining/tokenized/modalities/train_data_v1 /data/pretraining/20T_ende/modalities \
    --progress \
    --contimeout 60s \
    --timeout 600s \
    --retries 10 \
    --low-level-retries 20 \
    --retries-sleep 30s \
    --s3-chunk-size 512M \
    --s3-upload-concurrency 10 \
    --transfers 10 \
    --checkers 10 \
    --multi-thread-streams 10 \
    --multi-thread-cutoff 256M \
    --stats 10s \
    --log-level INFO \
    --log-file /data/results/logs/rclone/otc-modalities-download.log
'

# List sessions
screen -ls

# Reattach later
screen -r otc-modalities-download

# Follow the transfer log without reattaching
tail -f /data/results/logs/rclone/otc-modalities-download.log
```

### Upload checkpoints from AI Cloud to OTC
```bash
# rclone copy /data/results/modalities/modalities-8B-run-on-1T/2026-03-16__23-29-50_8acf0ce34841558a/checkpoints otc-s3:soofi/checkpoints/modalities/8B_on_1T \
rclone copy /data/results/modalities/modalities-8B-run-on-1T/2026-03-22__13-17-54_ba424592d8124518/checkpoints otc-s3:soofi/checkpoints/modalities/8B_on_1T \
  --progress \
  --contimeout 60s \
  --timeout 600s \
  --retries 10 \
  --low-level-retries 20 \
  --retries-sleep 30s \
  --s3-chunk-size 512M \
  --s3-upload-concurrency 10 \
  --transfers 10 \
  --checkers 10 \
  --multi-thread-streams 10 \
  --multi-thread-cutoff 256M \
  --stats 10s \
  --log-level INFO \
  --ignore-existing
```

```bash
rclone copy /data/results/nemotron-3-nano_on_20T_tokens/the-big-run-2/checkpoints otc-s3:soofi/checkpoints/bridge/nano_on_20T \
  --progress \
  --contimeout 60s \
  --timeout 600s \
  --retries 10 \
  --low-level-retries 20 \
  --retries-sleep 30s \
  --s3-chunk-size 512M \
  --s3-upload-concurrency 10 \
  --transfers 10 \
  --checkers 10 \
  --multi-thread-streams 10 \
  --multi-thread-cutoff 256M \
  --stats 10s \
  --log-level INFO \
  --ignore-existing
```
