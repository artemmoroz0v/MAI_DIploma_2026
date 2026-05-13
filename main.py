import math
import random
import time
import os
import csv
import json
import requests
from bs4 import BeautifulSoup
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

import folium
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score


# =========================================================
# УТИЛИТЫ
# =========================================================

def to_float(v):
    try:
        return float(v)
    except:
        return None


def safe_str(v):
    return "" if v is None else str(v).strip()


def euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def hamming_distance(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # км
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

# =========================================================
# ГЕОКОДЕР
# =========================================================

def geocode(address):
    try:
        url = f"https://nominatim.openstreetmap.org/search?q={address}&format=json"
        r = requests.get(url, timeout=5).json()
        if r:
            return float(r[0]["lat"]), float(r[0]["lon"])
    except:
        pass
    return 55.75, 37.61


# =========================================================
# СБОР ДАННЫХ
# =========================================================

class DataLoader:

    @staticmethod
    def parse_site(url):
        try:
            r = requests.get(url, timeout=10)
            soup = BeautifulSoup(r.text, "html.parser")

            name = soup.find("h1")
            name = name.text.strip() if name else "ОО"

            students = None
            teachers = None

            text = soup.get_text()

            import re
            s_match = re.search(r'(\d{3,4})\s*учен', text.lower())
            t_match = re.search(r'(\d{2,3})\s*учител', text.lower())

            if s_match:
                students = int(s_match.group(1))
            if t_match:
                teachers = int(t_match.group(1))

            return {
                "name": name,
                "region": "Россия",
                "students": students,
                "teachers": teachers,
                "latitude": None,
                "longitude": None,
            }
        except:
            return None

    @staticmethod
    def load_data():
        rows = []

        urls = [
            # Министерства и госорганы
            "https://edu.gov.ru/",
            "https://obrnadzor.gov.ru/",
            "https://minobrnauki.gov.ru/",

            # Реестры и госучреждения
            "https://bus.gov.ru/",
            "https://data.gov.ru/",

            # Региональные порталы данных
            "https://data.mos.ru/",
            "https://data.gov.spb.ru/",

            # Статистика
            "https://rosstat.gov.ru/",

            # Каталоги образовательных организаций
            "https://russiaedu.ru/schools",
            "https://asrfrb.ru/organizaczii-uchastniki/",

            # Дополнительно
            "https://edu.gov.ru/activity/statistics/",
            "https://edu.gov.ru/activity/main_activities/general_edu/",


            "https://www.aionlinecourse.com/ai-basics/x-means-clustering-algorithm",
            "https://www.sciencedirect.com/topics/computer-science/isodata-algorithm",
		
        ]

        for url in urls:
            row = DataLoader.parse_site(url)
            if row:
                rows.append(row)

        return rows


# =========================================================
# ПРЕДОБРАБОТКА
# =========================================================

class Preprocessor:

    @staticmethod
    def clean(rows):
        out = []

        for r in rows:
            lat = r.get("latitude")
            lon = r.get("longitude")

            if not lat or not lon:
                lat, lon = geocode(r.get("region"))

            out.append({
                "name": safe_str(r.get("name")),
                "region": safe_str(r.get("region")),
                "students": to_float(r.get("students")),
                "teachers": to_float(r.get("teachers")),
                "lat": lat,
                "lon": lon,
            })

        return out


# =========================================================
# КОДИРОВАНИЕ
# =========================================================

class Encoder:

    def fit(self, rows):
        self.regions = list({r["region"] for r in rows})

    def transform(self, rows):
        data = []

        for r in rows:
            region_vec = [1 if r["region"] == reg else 0 for reg in self.regions]

            vec_num = [
                (r["students"] or 0)/1000,
                (r["teachers"] or 0)/100
            ]

            data.append({
                "num": vec_num,
                "cat": region_vec,
                "geo": (r["lat"], r["lon"]),
                "raw": r
            })

        return data


# =========================================================
# КЛАСТЕРИЗАЦИЯ
# =========================================================

class AdaptiveClustering:

    def __init__(self, k=4):
        self.k = k

    def dist(self, a, b):
        w_num = 0.5
        w_cat = 0.2
        w_geo = 0.3

        d_num = euclidean(a["num"], b["num"])
        d_cat = hamming_distance(a["cat"], b["cat"])
        d_geo = haversine(a["geo"][0], a["geo"][1], b["geo"][0], b["geo"][1]) / 1000

        return w_num*d_num + w_cat*d_cat + w_geo*d_geo

    def fit(self, data):
        self.centroids = random.sample(data, min(self.k, len(data)))

        for _ in range(20):
            labels = []

            for d in data:
                ds = [self.dist(d, c) for c in self.centroids]
                labels.append(ds.index(min(ds)))

            new_centroids = []

            for i in range(len(self.centroids)):
                pts = [data[j] for j in range(len(data)) if labels[j] == i]
                if pts:
                    avg = [
                        sum(p["vec"][k] for p in pts)/len(pts)
                        for k in range(len(pts[0]["vec"]))
                    ]
                    new_centroids.append({"vec": avg})

            self.centroids = new_centroids

            # адаптация числа кластеров
            if len(self.centroids) > 1:
                variances = []

                for i in range(len(self.centroids)):
                    pts = [data[j] for j in range(len(data)) if labels[j] == i]
                    if len(pts) > 1:
                        var = sum(self.dist(p, self.centroids[i]) for p in pts)/len(pts)
                        variances.append(var)

                # если разброс большой — увеличиваем k
                if sum(variances)/len(variances) > 0.5 and self.k < 10:
                    self.k += 1
                    return self.fit(data)

        self.labels = labels
        return self

    def make_centroid(points):
        if not points:
            return None

        # числовые — среднее
        num_len = len(points[0]["num"])
        num = [
            sum(p["num"][i] for p in points) / len(points)
            for i in range(num_len)
        ]

        # категориальные — мода
        cat_len = len(points[0]["cat"])
        cat = []
        for i in range(cat_len):
            vals = [p["cat"][i] for p in points]
            cat.append(1 if sum(vals) >= len(vals)/2 else 0)

        # гео — среднее
        lat = sum(p["geo"][0] for p in points)/len(points)
        lon = sum(p["geo"][1] for p in points)/len(points)

        return {"num": num, "cat": cat, "geo": (lat, lon)}


# =========================================================
# МЕТРИКИ
# =========================================================

class Metrics:

    @staticmethod
    def summary(rows, labels):
        result = {}
        for r, l in zip(rows, labels):
            result.setdefault(l, []).append(r)

        out = []
        for k, items in result.items():
            out.append({
                "cluster": k,
                "count": len(items),
                "regions": list({i["region"] for i in items}),
                "types": ["ОО"],
                "avg_students": round(sum(i["students"] for i in items)/len(items), 2),
                "avg_teachers": round(sum(i["teachers"] for i in items)/len(items), 2),
            })
        return out


# =========================================================
# КАРТА
# =========================================================

class MapView:

    @staticmethod
    def draw(rows, labels):
        m = folium.Map(location=[55, 37], zoom_start=4)

        colors = ["red", "blue", "green", "purple"]

        for r, l in zip(rows, labels):
            folium.CircleMarker(
                [r["lat"], r["lon"]],
                radius=5,
                color=colors[l % 4],
                fill=True
            ).add_to(m)

        m.save("map.html")


# =========================================================
# СИСТЕМА
# =========================================================

class System:

    def run(self, n_clusters=4):
        rows = DataLoader.load_data()
        rows = Preprocessor.clean(rows)

        enc = Encoder()
        enc.fit(rows)
        data = enc.transform(rows)

        model = AdaptiveClustering(n_clusters)
        model.fit(data)

        self.labels = model.labels
        self.rows = rows
        self.summary = Metrics.summary(rows, self.labels)

        X = [d["vec"] for d in data]

        if len(X) >= 2:
            DBSCAN().fit(X)
            AgglomerativeClustering(n_clusters=n_clusters).fit(X)

        if len(X) >= 3:
            try:
                kmeans_score = silhouette_score(X, self.labels)

                db = DBSCAN().fit(X)
                db_labels = db.labels_
                if len(set(db_labels)) > 1:
                    db_score = silhouette_score(X, db_labels)

                ag = AgglomerativeClustering(n_clusters=n_clusters).fit(X)
                ag_score = silhouette_score(X, ag.labels_)

                print("Silhouette:")
                print("KMeans:", kmeans_score)
                print("DBSCAN:", db_score if 'db_score' in locals() else "N/A")
                print("Agglomerative:", ag_score)
            except:
                pass

        MapView.draw(rows, self.labels)

    def export_results_csv(self):
        with open("clustered_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["name", "region", "cluster"])
            for r, l in zip(self.rows, self.labels):
                w.writerow([r["name"], r["region"], l])

    def export_results_json(self):
        data = []
        for r, l in zip(self.rows, self.labels):
            r_copy = dict(r)
            r_copy["cluster"] = l
            data.append(r_copy)

        with open("clustered_results.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


# =========================================================
# UI
# =========================================================

def render_page(title, content):
    return f"""
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
body {{margin:0;font-family:Arial;background:#f4f6f9;}}
.header {{display:flex;align-items:center;gap:20px;padding:15px;background:#2c3e50;color:white;}}
.header img {{height:50px;}}
.container {{padding:30px;}}
.card {{background:white;padding:20px;margin-bottom:20px;border-radius:10px;}}
button {{padding:12px;background:#3498db;color:white;border:none;border-radius:6px;cursor:pointer;}}
table {{width:100%;border-collapse:collapse;}}
th, td {{border:1px solid #ccc;padding:8px;}}
.footer {{text-align:center;padding:15px;background:#2c3e50;color:white;}}
</style>
</head>
<body>

<div class="header">
<img src="/logo.png">
<h2>Система кластеризации образовательных организаций</h2>
</div>

<div class="container">
{content}
</div>

<div class="footer">© 2026 ВКР</div>

</body>
</html>
"""


# =========================================================
# ВЕБ
# =========================================================

SYSTEM_INSTANCE = System()


class Handler(BaseHTTPRequestHandler):

    def do_GET(self):
        global SYSTEM_INSTANCE

        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path == "/":
            content = """
            <div class="card">
                <form method="get" action="/run">
                    <label>Число кластеров:
                        <input type="number" name="k" value="4">
                    </label><br><br>
                    <button>Запустить</button>
                </form>
            </div>
            """
            self.send(render_page("Главная", content))

        elif path == "/run":
            k = int(params.get("k", ["4"])[0])

            SYSTEM_INSTANCE.run(k)
            SYSTEM_INSTANCE.export_results_csv()
            SYSTEM_INSTANCE.export_results_json()

            rows_html = ""
            for item in SYSTEM_INSTANCE.summary:
                rows_html += f"""
                <tr>
                    <td>{item['cluster']}</td>
                    <td>{item['count']}</td>
                    <td>{", ".join(item['regions'])}</td>
                    <td>{item['avg_students']}</td>
                    <td>{item['avg_teachers']}</td>
                </tr>
                """

            content = f"""
            <div class="card">
                <h3>Результаты</h3>
                <table>
                    <tr>
                        <th>Кластер</th>
                        <th>Кол-во</th>
                        <th>Регионы</th>
                        <th>Ученики</th>
                        <th>Учителя</th>
                    </tr>
                    {rows_html}
                </table>
            </div>

            <div class="card">
                <a href="/map"><button>Карта</button></a>
            </div>
            """

            self.send(render_page("Результаты", content))

        elif path == "/map":
            content = """
            <div class="card">
                <iframe src="/map_file" width="100%" height="600"></iframe>
            </div>
            """
            self.send(render_page("Карта", content))

        elif path == "/map_file":
            with open("map.html", encoding="utf-8") as f:
                self.send_raw(f.read())

        elif path == "/logo.png":
            with open("logo.png", "rb") as f:
                self.send_binary(f.read(), "image/png")

    def send(self, txt):
        data = txt.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(data)

    def send_raw(self, txt):
        self.send_response(200)
        self.send_header("Content-type", "text/html")
        self.end_headers()
        self.wfile.write(txt.encode())

    def send_binary(self, data, t):
        self.send_response(200)
        self.send_header("Content-type", t)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        return


# =========================================================
# ЗАПУСК
# =========================================================

if __name__ == "__main__":
    server = HTTPServer(("localhost", 8000), Handler)
    print("http://localhost:8000")
    server.serve_forever()