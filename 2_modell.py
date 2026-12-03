# 2_modell.py · Taxi: Fahrpreis vorhersagen – zwei Modelle und die Baseline auf Testdaten vergleichen,
# ein Modell und die Testwerte speichern
# Start im Projektordner (nach 1_daten.py):  python 2_modell.py

import sqlite3

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

verbindung = sqlite3.connect("app_daten/projekt.db")
daten = pd.read_sql("SELECT * FROM fahrten", verbindung, parse_dates=["abholzeit"])
verbindung.close()

# ---------- wie in der Vorlage für Schritt 7 (Praktikum W8) ----------
ziel = "fare_amount"                                          # die Spalte, die vorhergesagt wird
merkmale = ["stunde", "wochentag", "abholzone", "zielzone"]   # die Eingabefelder der Vorhersage
# Ausgeschlossen (Karte 6): trip_distance und tpep_dropoff_datetime – vor der Fahrt kennt man sie noch nicht

daten = daten.dropna(subset=merkmale + [ziel])           # Zeilen mit fehlenden Werten fallen weg
daten = daten.sort_values("abholzeit")                   # zeitlich: nach der Zeit sortieren
X = pd.get_dummies(daten[merkmale])                      # Textspalten (hier die Zonen) werden zu 0/1-Spalten
y = daten[ziel]
# Zeitlich trennen (Karte 6): nicht mischen (shuffle=False), die letzten 20 % der Fahrten sind die Testdaten,
# knapp die letzte Woche. So wird das Modell an Fahrten geprüft, die nach allen Lernfahrten kommen, wie in der App.
# Steht auf der Karte nicht „zeitlich trennen“, wird zufällig getrennt: shuffle=False weglassen, wie in der Vorlage
X_lernen, X_testen, y_lernen, y_testen = train_test_split(X, y, test_size=0.2, random_state=0, shuffle=False)
erste_testfahrt = daten["abholzeit"].iloc[len(X_lernen)]
print(f"{len(X_lernen)} Fahrten zum Lernen, {len(X_testen)} zum Testen, zeitlich geteilt: Test ab {erste_testfahrt}")
print()

# Random Forest mit Standardwerten rechnet lange und wird groß (Karte 6): 50 Bäume, höchstens 12 Ebenen tief
modelle = {"lineare Regression": LinearRegression(),
           "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=12, random_state=0),
           "Baseline (Mittelwert)": DummyRegressor(strategy="mean")}   # sagt immer den Mittelwert der Lerndaten

ergebnisse = []
for name, model in modelle.items():
    model.fit(X_lernen, y_lernen)                        # lernen
    geraten = model.predict(X_testen)                    # die Testdaten vorhersagen
    mae = mean_absolute_error(y_testen, geraten)
    ergebnisse.append({"Modell": name, "MAE": mae})
    print(f"{name:28s} MAE = {mae:.2f} $")
testwerte = pd.DataFrame(ergebnisse)                     # die Tabelle der Testwerte

# Vor der Wahl: Passen die Vorhersagen zu echten Preisen?
# - Sagt ein Modell unmögliche, negative Preise vorher?
# - Fahrten mit dem JFK-Tarif kosten fast alle genau 70 $ (Ausgabe von 1_daten.py). Was sagen die Modelle für
#   Midtown Center nach JFK Airport vorher, Freitag 17 Uhr? Die Eingabe bekommt ihre 0/1-Spalten wie in der App
beispiel = pd.DataFrame([{"stunde": 17, "wochentag": 4, "abholzone": "Midtown Center", "zielzone": "JFK Airport"}])
X_beispiel = pd.get_dummies(pd.concat([daten[merkmale], beispiel])).tail(1)
print()
for name in ["lineare Regression", "Random Forest"]:
    negativ = (modelle[name].predict(X_testen) < 0).sum()
    jfk = modelle[name].predict(X_beispiel)[0]
    print(f"{name:28s} negative Preise bei {negativ} von {len(X_testen)} Testfahrten, "
          f"Midtown Center nach JFK Airport: {jfk:.2f} $")

# ---------- speichern (W10) ----------
testwerte.to_csv("app_daten/testwerte.csv", index=False)
# Meist nimmt man das Modell mit dem kleinsten MAE, hier wäre das die lineare Regression. Gewählt ist trotzdem der
# Random Forest: Die lineare Regression trifft den JFK-Festpreis nicht und sagt für manche Fahrten negative Preise
# vorher. Der Random Forest mittelt echte Preise aus den Lerndaten, so lernt er auch den Festpreis
joblib.dump(modelle["Random Forest"], "app_daten/modell.joblib")
print()
print("gespeichert: app_daten/modell.joblib (Random Forest) · app_daten/testwerte.csv")
