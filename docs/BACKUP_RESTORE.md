# Panduan Backup & Restore Database dan Berkas Citra

## 1. Backup Harian (PostgreSQL + Folder Storage)
Disarankan menjalankan backup otomatis setiap hari di luar jam operasional.

### Backup Database (Docker Compose)
```bash
docker compose exec -T db pg_dump -U postgres -d irisvision -F c -f /tmp/irisvision_backup.dump
docker compose cp db:/tmp/irisvision_backup.dump ./backups/irisvision_$(date +%F).dump
```

### Backup Berkas Foto Fundus & Heatmap
```bash
docker run --rm -v irisvision_ai_iris_storage:/data -v $(pwd)/backups:/backup alpine \
  tar czf /backup/storage_$(date +%F).tar.gz -C /data .
```

## 2. Prosedur Restore (Pemulihan)
1. Hentikan container `api` agar tidak ada transaksi aktif:
   ```bash
   docker compose stop api
   ```
2. Restore database PostgreSQL:
   ```bash
   docker compose cp ./backups/irisvision_YYYY-MM-DD.dump db:/tmp/restore.dump
   docker compose exec -T db pg_restore -U postgres -d irisvision --clean --if-exists /tmp/restore.dump
   ```
3. Restore berkas foto fundus & heatmap:
   ```bash
   docker run --rm -v irisvision_ai_iris_storage:/data -v $(pwd)/backups:/backup alpine \
     tar xzf /backup/storage_YYYY-MM-DD.tar.gz -C /data
   ```
4. Jalankan kembali container `api` dan verifikasi `/health`:
   ```bash
   docker compose start api
   curl http://localhost:8080/health
   ```
