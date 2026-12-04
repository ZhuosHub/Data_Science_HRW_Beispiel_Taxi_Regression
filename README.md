# Taxi: Welchen Fahrpreis zeigen wir vor der Fahrt an?

Beispielprojekt zum Kurs Data Science (Karte 6, Regression). Die Webseite zeigt mit Absicht nur, was der Leitfaden
verlangt, dazu zwei Seiten für den Demo Day: Einstieg und Modellwahl.

## Frage

Für den Betreiber einer Taxi-App in New York: **Welchen Fahrpreis zeigen wir vor der Fahrt an?** Vorhergesagt wird
der Fahrpreis laut Taxameter in Dollar (`fare_amount`) aus dem, was vor der Fahrt bekannt ist: Abholzeit, Abholzone
und Zielzone.

## Daten

- **Quelle:** NYC Taxi & Limousine Commission (TLC), `nyc.gov/site/tlc/about/tlc-trip-record-data.page`. Die Seite
  nennt keine Lizenz, deshalb liegen die Rohdaten nicht bei und auf GitHub fehlt auch `app_daten/projekt.db`.
  **`1_daten.py` lädt die Rohdaten beim ersten Start** in den Ordner `daten/` (65 MB).
- **Rohdaten:** `yellow_tripdata_2026-06.parquet`. Eine Zeile ist eine Fahrt eines gelben Taxis; 3 837 248 Zeilen,
  21 Spalten (2 Zeitpunkte, 17 mit Zahlen, 2 mit Text). Fehlende Werte: `request_source` und fünf Spalten bei den
  1 013 500 Fahrten mit Flex Fare (`payment_type` 0). Dort legt eine App den Preis vorher fest, das Taxameter läuft
  nicht.
- **Zweite Quelle:** `taxi_zone_lookup.csv` von derselben Seite, Name und Bezirk jeder Taxizone; verknüpft über
  `PULocationID` und `DOLocationID`.
- **Nach `1_daten.py`:** Tabelle `fahrten` in `app_daten/projekt.db`, eine Stichprobe von 100 000 bereinigten
  Fahrten: 9 Spalten, keine fehlenden Werte.

## Ablaufbild

![Ablauf](bilder/ablauf.png)

## Ergebnis

- **Wir nehmen den Random Forest,** obwohl die lineare Regression in der zeitlichen Kreuzvalidierung auf den
  Lernfahrten den kleineren MAE hat (6,64 $ gegenüber 6,83 $), **weil** er den JFK-Festpreis trifft. Fahrten mit dem
  JFK-Tarif kosten fast alle genau 70 $. Für Midtown Center nach JFK Airport, Freitag 17 Uhr, sagt der Random Forest
  71,49 $ vorher, die lineare Regression 56,11 $. Für 40 der 80 000 Lernfahrten sagt sie sogar negative Preise.
- **Testwerte (MAE):** lineare Regression 6,58 $, Random Forest 6,87 $, Baseline (immer der Mittelwert) 11,63 $.
  Getestet mit den letzten 20 % der Fahrten, denn die App schätzt künftige Fahrten.
- **Für die Frage:** Die App kann vor der Fahrt einen Preis zeigen, der im Mittel 6,87 $ danebenliegt, die Baseline
  11,63 $. Das ist mehr als ein Drittel des mittleren Preises von 19,40 $, deshalb sollte die App nur einen
  ungefähren Preis zeigen, auf ganze Dollar gerundet.

## Screenshots

Links im Menü stehen der Einstieg, die drei Seiten aus dem Leitfaden und vor dem Fahrpreis die Modellwahl. Seite 1
und 2 verteilen sich auf mehrere Bildschirme.

![Seite 1, Daten](bilder/seite1.png)
![Seite 2, Erkenntnisse](bilder/seite2.png)
![Seite 3, Vorhersage](bilder/seite3.png)

## Start

Im Projektordner ausführen, denn die Pfade im Code sind relativ:

```
python -m pip install -r requirements.txt
python 1_daten.py
python 2_modell.py
streamlit run 3_app.py
```

Aus dem Moodle-ZIP genügen die erste und die letzte Zeile, die Ergebnisse liegen schon in `app_daten/`. Von GitHub
fehlt `projekt.db`, dann vorher `python 1_daten.py` ausführen. Findet der Rechner `streamlit` nicht:
`python -m streamlit run 3_app.py`. Getestet mit Python 3.12 und 3.14 unter Windows. Die Versionen in
`requirements.txt` sind die, mit denen `modell.joblib` gespeichert wurde. Nicht verlangt sind `.streamlit/config.toml`
(größere Schrift) und `.gitignore`.

## KI

Code und Texte hat ein KI-Assistent (Claude) nach den Vorgaben des Kurses geschrieben. Die Zahlen stammen aus den
Daten und den Ausgaben der Programme, nicht von der KI; was Flex Fare ist, steht bei der TLC.
