# 1_daten.py · Taxi: Rohdaten holen und lesen, bereinigen, Stichprobe ziehen, verknüpfen,
# in app_daten/projekt.db speichern
# Start im Projektordner:  python 1_daten.py
# Für Ihr Projekt: Ändern Sie jede Stelle mit ANPASSEN, der Rest darf bleiben

import os
import sqlite3
import urllib.request

import pandas as pd

# ANPASSEN: QUELLE und DATEIEN braucht nur Teil 0, STICHPROBE nur 2.5
QUELLE = "https://d37ci6vzurychx.cloudfront.net/"          # Downloads der NYC Taxi & Limousine Commission (TLC)
DATEIEN = {"yellow_tripdata_2026-06.parquet": QUELLE + "trip-data/yellow_tripdata_2026-06.parquet",
           "taxi_zone_lookup.csv": QUELLE + "misc/taxi_zone_lookup.csv"}
STICHPROBE = 100000                                         # so viele Fahrten kommen in projekt.db


def zahl(x):
    """100000 → '100 000' (Tausender mit Leerzeichen)."""
    return f"{x:,}".replace(",", " ")


# ====================================================================== 0 Holen (Zusatz, nur in diesem Beispiel)
# ANPASSEN: löschen, wenn Ihre Rohdaten schon in daten/ liegen
# Die Rohdaten liegen nicht bei, weil die Quelle keine Lizenz nennt. Beim ersten Start lädt dieser Teil sie
# nach daten/ (65 MB)
os.makedirs("daten", exist_ok=True)
for name, url in DATEIEN.items():
    if not os.path.exists("daten/" + name):
        print(f"lade {name} herunter ...")
        urllib.request.urlretrieve(url, "daten/" + name)

# ====================================================================== 1 Lesen und verstehen
# ANPASSEN: Ihre Rohdaten und Ihre zweite Quelle
fahrten = pd.read_parquet("daten/yellow_tripdata_2026-06.parquet")    # eine Zeile = eine Fahrt (Paket pyarrow)
zonen = pd.read_csv("daten/taxi_zone_lookup.csv")                       # zweite Quelle: eine Zeile = eine Taxizone

# Zustand vorher für die Vorher-nachher-Tabelle: nur die Zahlen, eine Kopie bräuchte zu viel Speicher
zeilen_roh = len(fahrten)
spalten_roh = fahrten.shape[1]
fehlend_roh = fahrten.isna().sum().sum()

# ANPASSEN: Verstehen. Was ist eine Zeile, wie viele gibt es, welche Datentypen, wo fehlen Werte?
print(f"{zahl(zeilen_roh)} Fahrten, {spalten_roh} Spalten")
print(fahrten.dtypes.value_counts().to_string())                 # Zeitpunkte, Zahlen, Text
leer_je_spalte = fahrten.isna().sum()
print(leer_je_spalte[leer_je_spalte > 0].to_string())
print("davon Flex Fare (payment_type 0):", zahl((fahrten["payment_type"] == 0).sum()))
# Der Flughafen JFK hat einen eigenen Tarif (Data Dictionary: RatecodeID 2 = JFK). Welche Preise kommen dort vor?
jfk_preise = fahrten[fahrten["RatecodeID"] == 2]["fare_amount"]
print("JFK-Tarif, häufigste Preise:", jfk_preise.value_counts().head(3).to_dict())
print(f"{len(zonen)} Zonen, die letzten drei:")
print(zonen.tail(3).to_string(index=False))                      # 264 und 265 stehen für unbekannte Orte (Karte 6)
print()

# ====================================================================== 2 Bereinigen
# ANPASSEN: mindestens drei Änderungen von Ihrer Karte, je Änderung ein Schritt wie hier
# 2.1 Nur Fahrten, die im Juni 2026 beginnen: Ein paar Zeilen stammen aus anderen Monaten, die älteste aus 2008
fahrten = fahrten[fahrten["tpep_pickup_datetime"].between("2026-06-01", "2026-06-30 23:59:59")]
zeilen_juni = len(fahrten)

# 2.2 Flex Fare (payment_type 0) entfernen: Dort legt eine App den Preis vorher fest, das Taxameter läuft nicht.
#     Wir schätzen aber den Preis laut Taxameter. Außerdem sind dort fünf Spalten leer
fahrten = fahrten[fahrten["payment_type"] != 0]
zeilen_ohne_flex = len(fahrten)

# 2.3 Unplausible Fahrten entfernen: Preis oder Strecke 0 oder kleiner, Ankunft nicht nach der Abfahrt
fahrten = fahrten[(fahrten["fare_amount"] > 0) & (fahrten["trip_distance"] > 0)
                  & (fahrten["tpep_dropoff_datetime"] > fahrten["tpep_pickup_datetime"])]
zeilen_plausibel = len(fahrten)

# 2.4 Zonen 264 und 265 heißen „Unknown“ und „Outside of NYC“: Der Ort ist unbekannt oder außerhalb von New York
fahrten = fahrten[~fahrten["PULocationID"].isin([264, 265]) & ~fahrten["DOLocationID"].isin([264, 265])]
zeilen_bekannt = len(fahrten)

# 2.5 Stichprobe (Karte 6): 100 000 Fahrten reichen für Grafiken und Modell und rechnen viel schneller
fahrten = fahrten.sample(STICHPROBE, random_state=0)

# 2.6 Aus der Abholzeit die Stunde und den Wochentag (0 = Montag) machen: Das sind Eingabefelder der Vorhersage
fahrten["abholzeit"] = fahrten["tpep_pickup_datetime"]
fahrten["stunde"] = fahrten["abholzeit"].dt.hour
fahrten["wochentag"] = fahrten["abholzeit"].dt.day_of_week

# ====================================================================== 3 Verknüpfen
# ANPASSEN: Ihre zweite Quelle verknüpfen, danach mit assert die Zeilenzahl prüfen
# Jede Fahrt bekommt den Namen und den Bezirk ihrer Abhol- und ihrer Zielzone: zweimal verknüpfen, vorher umbenennen
zonen["Borough"] = zonen["Borough"].replace("EWR", "Flughafen Newark")   # der „Bezirk“ EWR ist der Flughafen Newark
abholorte = zonen.rename(columns={"LocationID": "PULocationID", "Borough": "abholbezirk", "Zone": "abholzone"})
zielorte = zonen.rename(columns={"LocationID": "DOLocationID", "Borough": "zielbezirk", "Zone": "zielzone"})
zeilen = len(fahrten)
# validate="many_to_one": Rechts darf jede Zone nur einmal stehen, sonst bricht das Programm ab
fahrten = fahrten.merge(abholorte[["PULocationID", "abholbezirk", "abholzone"]], on="PULocationID", how="left",
                        validate="many_to_one")
fahrten = fahrten.merge(zielorte[["DOLocationID", "zielbezirk", "zielzone"]], on="DOLocationID", how="left",
                        validate="many_to_one")
assert len(fahrten) == zeilen       # keine Fahrt verloren, keine doppelt

# ANPASSEN: nur die Spalten, die Grafiken und Modell brauchen.
# trip_distance steht nur für die Grafik zum Zusammenhang darin
daten = fahrten[["abholzeit", "stunde", "wochentag", "abholbezirk", "abholzone", "zielbezirk", "zielzone",
                 "trip_distance", "fare_amount"]]

# ====================================================================== 4 Vorher-nachher-Tabelle
# ANPASSEN: je Änderung eine Zeile, zum Schluss die ganze Tabelle vorher und nachher
vorher_nachher = pd.DataFrame([
    {"änderung": "nur Juni 2026", "spalte": "tpep_pickup_datetime",
     "vorher": f"{zahl(zeilen_roh)} Zeilen", "nachher": f"{zahl(zeilen_juni)} Zeilen",
     "warum": "einige Fahrten aus anderen Monaten"},
    {"änderung": "Flex Fare entfernt", "spalte": "payment_type",
     "vorher": f"{zahl(zeilen_juni)} Zeilen", "nachher": f"{zahl(zeilen_ohne_flex)} Zeilen",
     "warum": "Preis nicht vom Taxameter, 5 Spalten leer"},
    {"änderung": "unplausible Fahrten entfernt", "spalte": "fare_amount, trip_distance, Zeiten",
     "vorher": f"{zahl(zeilen_ohne_flex)} Zeilen", "nachher": f"{zahl(zeilen_plausibel)} Zeilen",
     "warum": "Preis oder Strecke 0 oder negativ, Ankunft nicht nach Abfahrt"},
    {"änderung": "unbekannte Zonen entfernt", "spalte": "PULocationID, DOLocationID",
     "vorher": f"{zahl(zeilen_plausibel)} Zeilen", "nachher": f"{zahl(zeilen_bekannt)} Zeilen",
     "warum": "Zonen 264 und 265: Ort unbekannt oder außerhalb von New York"},
    {"änderung": "Stichprobe", "spalte": "alle",
     "vorher": f"{zahl(zeilen_bekannt)} Zeilen", "nachher": f"{zahl(len(daten))} Zeilen",
     "warum": "reicht für Grafiken und Modell"},
    {"änderung": "Abholzeit zerlegt", "spalte": "stunde, wochentag",
     "vorher": "Zeitpunkt", "nachher": "Stunde und Wochentag", "warum": "Eingabefelder der Vorhersage"},
    {"änderung": "Zonen als Namen", "spalte": "abholzone, zielzone u. a.",
     "vorher": "Nummer, z. B. 132", "nachher": "Name, z. B. JFK Airport",
     "warum": "lesbar, mit Bezirk für die Grafiken"},
    {"änderung": "nur nötige Spalten", "spalte": "alle",
     "vorher": f"{spalten_roh} Spalten", "nachher": f"{daten.shape[1]} Spalten",
     "warum": "Grafiken und Modell brauchen nur diese"},
    {"änderung": "ganze Tabelle", "spalte": "alle",
     "vorher": f"{zahl(zeilen_roh)} Zeilen, {zahl(fehlend_roh)} fehlend",
     "nachher": f"{zahl(len(daten))} Zeilen, {zahl(daten.isna().sum().sum())} fehlend",
     "warum": "vorher: leer bei Flex Fare und in request_source"},
])

# ====================================================================== 5 Speichern
os.makedirs("app_daten", exist_ok=True)
vorher_nachher.to_csv("app_daten/vorher_nachher.csv", index=False)

verbindung = sqlite3.connect("app_daten/projekt.db")
# ANPASSEN: Name der Tabelle, derselbe in 2_modell.py und 3_app.py
daten.to_sql("fahrten", verbindung, if_exists="replace", index=False)
verbindung.close()

print(vorher_nachher.to_string(index=False))
print(f"gespeichert: app_daten/projekt.db, Tabelle fahrten mit {zahl(len(daten))} Zeilen · "
      f"app_daten/vorher_nachher.csv")
