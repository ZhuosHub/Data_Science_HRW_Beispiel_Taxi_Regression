# 2_modell.py · Taxi: Fahrpreis vorhersagen – mit Kreuzvalidierung auf den Lernfahrten ein Modell wählen, dann zwei
# Modelle und die Baseline einmal auf den Testdaten messen, das Modell und die Testwerte speichern
# Start im Projektordner (nach 1_daten.py):  python 2_modell.py

import sqlite3

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, train_test_split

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
# Zeitlich trennen (Karte 6): nicht mischen (shuffle=False), die letzten 20 % der Fahrten sind die Testdaten. So wird
# das Modell an späteren Fahrten geprüft, wie in der App. Zufällig trennen: shuffle=False weglassen
X_lernen, X_testen, y_lernen, y_testen = train_test_split(X, y, test_size=0.2, random_state=0, shuffle=False)
erste_testfahrt = daten["abholzeit"].iloc[len(X_lernen)]
print(f"{len(X_lernen)} Fahrten zum Lernen, {len(X_testen)} zum Testen, zeitlich geteilt: Test ab {erste_testfahrt}")
print()

# Random Forest mit Standardwerten rechnet lange und wird groß (Karte 6): 50 Bäume, höchstens 12 Ebenen tief
modelle = {"lineare Regression": LinearRegression(),
           "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=12, random_state=0),
           "Baseline (Mittelwert)": DummyRegressor(strategy="mean")}   # sagt immer den Mittelwert der Lerndaten

# ---------- wählen (W9): Kreuzvalidierung auf den Lernfahrten, die Testdaten bleiben liegen ----------
# TimeSeriesSplit prüft wie die App immer mit späteren Fahrten. scikit-learn gibt den MAE negativ aus, daher das Minus
for name in ["lineare Regression", "Random Forest"]:
    werte = cross_val_score(modelle[name], X_lernen, y_lernen, cv=TimeSeriesSplit(n_splits=5),
                            scoring="neg_mean_absolute_error")
    print(f"{name:28s} MAE in der Kreuzvalidierung = {-werte.mean():.2f} $")

# Passen die Vorhersagen zu echten Preisen? Geprüft mit den Lernfahrten, nicht mit den Testdaten
# - Sagt ein Modell unmögliche, negative Preise vorher?
# - Fahrten mit dem JFK-Tarif kosten fast alle genau 70 $ (Ausgabe von 1_daten.py). Was sagen die Modelle für
#   Midtown Center nach JFK Airport vorher, Freitag 17 Uhr? Die Eingabe bekommt ihre 0/1-Spalten wie in der App
for model in modelle.values():
    model.fit(X_lernen, y_lernen)                        # lernen, mit allen Lernfahrten
beispiel = pd.DataFrame([{"stunde": 17, "wochentag": 4, "abholzone": "Midtown Center", "zielzone": "JFK Airport"}])
X_beispiel = pd.get_dummies(pd.concat([daten[merkmale], beispiel])).tail(1)
print()
for name in ["lineare Regression", "Random Forest"]:
    negativ = (modelle[name].predict(X_lernen) < 0).sum()
    jfk = modelle[name].predict(X_beispiel)[0]
    print(f"{name:28s} negative Preise bei {negativ} von {len(X_lernen)} Lernfahrten, "
          f"Midtown Center nach JFK Airport: {jfk:.2f} $")
print()
# Meist nimmt man das Modell mit dem kleinsten MAE in der Kreuzvalidierung, hier wäre das die lineare Regression.
# Gewählt ist trotzdem der Random Forest: Die lineare Regression trifft den JFK-Festpreis nicht und sagt für manche
# Fahrten negative Preise vorher. Der Random Forest mittelt echte Preise aus den Lerndaten, so lernt er auch den
# Festpreis

# ---------- einmal testen: die Modelle und die Baseline, an der Wahl ändert das nichts ----------
ergebnisse = []
for name, model in modelle.items():
    geraten = model.predict(X_testen)                    # die Testdaten vorhersagen
    mae = mean_absolute_error(y_testen, geraten)
    ergebnisse.append({"Modell": name, "MAE": mae})
    print(f"{name:28s} MAE im Test = {mae:.2f} $")
testwerte = pd.DataFrame(ergebnisse)                     # die Tabelle der Testwerte

# ---------- speichern (W10) ----------
testwerte.to_csv("app_daten/testwerte.csv", index=False)
joblib.dump(modelle["Random Forest"], "app_daten/modell.joblib")
print()
print("gespeichert: app_daten/modell.joblib (Random Forest) · app_daten/testwerte.csv")
