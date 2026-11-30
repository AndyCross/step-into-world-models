#!/usr/bin/env bash
# How static/data/office-hourly.csv was made, for the world models 105 post.
#
# The source is a backup of the office hub's two databases (an InfluxDB 1.8
# portable backup and a TimescaleDB pg_dump), restored into two throwaway local
# containers:
#
#     docker run -d --name wm-influx -v "$BACKUP/influx-backup:/backup:ro" influxdb:1.8
#     docker exec wm-influx influxd restore -portable /backup
#     docker run -d --name wm-pg -e POSTGRES_USER=unitymon -e POSTGRES_DB=unitymon \
#       -e POSTGRES_PASSWORD=x -v "$BACKUP:/b:ro" timescale/timescaledb-ha:pg16
#     # the dump was taken from timescaledb 2.26.3, so match it before restoring
#     docker exec wm-pg psql -U unitymon -d unitymon -c "drop extension timescaledb; create extension timescaledb version '2.26.3';"
#     docker exec wm-pg psql -U unitymon -d unitymon -c "select timescaledb_pre_restore();"
#     docker exec wm-pg pg_restore -U unitymon -d unitymon --no-owner /b/timescale.dump
#     docker exec wm-pg psql -U unitymon -d unitymon -c "select timescaledb_post_restore();"
#
# Then run this from the repo root. Only hourly means leave the machine: no
# coordinates, no request URLs (the weather rows carry the API key in one), and
# no motion sensor.
set -euo pipefail
OUT=${1:-static/data/office-hourly.csv}
TMP=$(mktemp -d)

# room temperature and humidity, one Zigbee sensor, since 17 April
docker exec wm-influx influx -precision rfc3339 -format csv -database sensor_data -execute \
  "select mean(temperature) as t, mean(humidity) as h from sensor_data where time > '2026-04-17' group by time(1h)" > "$TMP/indoor.csv"
# outside, from OpenWeatherMap every twelve minutes, for a point in east London
# (the hub's configured location, not the office's)
docker exec wm-influx influx -precision rfc3339 -format csv -database weather -execute \
  "select mean(main_temp) as o, mean(main_humidity) as oh from openweathermap where time > '2026-04-17' group by time(1h)" > "$TMP/outdoor.csv"
# the door contact sensor, as its last reported state in each hour (Postgres keeps it from 30 July)
docker exec wm-pg psql -U unitymon -d unitymon -At -F, -c "
with h as (select generate_series('2026-07-30'::timestamptz, '2026-11-03 10:00'::timestamptz, '1 hour') hr)
select to_char(hr at time zone 'UTC', 'YYYY-MM-DD\"T\"HH24'),
  (select case when readings->>'contact' = 'false' then 1 else 0 end from device_readings_history d
   where device_id = 'zigbee:0x0ceff6fffef1425a' and d.time < hr + interval '1 hour' order by time desc limit 1)
from h" > "$TMP/door.csv"

python3 -I - "$TMP" "$OUT" <<'EOF'
import csv, sys
tmp, out = sys.argv[1], sys.argv[2]
def load(name, cols):
    return {r["time"][:13]: [r[c] for c in cols] for r in csv.DictReader(open(f"{tmp}/{name}"))}
room, outside = load("indoor.csv", ["t", "h"]), load("outdoor.csv", ["o", "oh"])
door = {k: v for k, v in csv.reader(open(f"{tmp}/door.csv"))}
f = lambda v: f"{float(v):.2f}" if v else ""
with open(out, "w") as w:
    w.write("hour_utc,room_c,room_rh,outside_c,outside_rh,door_open\n")
    for k in sorted(room):
        if "2026-04-17T15" <= k <= "2026-11-03T10":
            o = outside.get(k, ["", ""])
            w.write(",".join([k + ":00Z", f(room[k][0]), f(room[k][1]), f(o[0]), f(o[1]), door.get(k, "")]) + "\n")
EOF
rm -r "$TMP"
echo "wrote $OUT"
