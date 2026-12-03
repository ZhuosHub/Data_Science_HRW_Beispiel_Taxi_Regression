# Taxi: Welchen Fahrpreis zeigen wir vor der Fahrt an?

Beispielprojekt zum Kurs Data Science (Karte 6, Regression): So sieht ein fertiger Projektordner aus. Die Webseite
zeigt mit Absicht nur das, was der Leitfaden für ihre drei Seiten verlangt.

## Frage

Für den Betreiber einer Taxi-App in New York: **Welchen Fahrpreis zeigen wir vor der Fahrt an?** Vorhergesagt wird
schon vor der Fahrt der Fahrpreis laut Taxameter in Dollar (`fare_amount`, Regression), aus Abholzeit, Abholzone und
Zielzone.

## Daten

- **Quelle:** NYC Taxi & Limousine Commission (TLC), `nyc.gov/site/tlc/about/tlc-trip-record-data.page`. Was die
  Spalten bedeuten, steht dort im Data Dictionary für die gelben Taxis. Nur in diesem Beispiel liegen die Rohdaten
  nicht bei, denn die Seite nennt keine Lizenz; deshalb fehlt auf GitHub auch `app_daten/projekt.db`. **`1_daten.py`
  lädt die Rohdaten beim ersten Start selbst in den Ordner `daten/`** (65 MB, je nach Verbindung einige Minuten) und
  liest sie danach dort.
- **Rohdaten:** `yellow_tripdata_2026-06.parquet`, eine Zeile ist eine Fahrt eines gelben Taxis. 3 837 248 Fahrten,
  21 Spalten: Abhol- und Ankunftszeit als Zeitpunkte, 17 Spalten mit Zahlen (Preise, Strecke, Zonen als Nummer) und
  2 mit Text. Bei 1 013 500 Fahrten ist `payment_type` 0, „Flex Fare“: Dort legt eine App den Preis vor der Fahrt
  fest, das Taxameter läuft nicht (TLC). Bei diesen Fahrten sind fünf Spalten leer, zum Beispiel `passenger_count`
  und `RatecodeID`. `request_source` ist bei 2 824 068 Fahrten leer. 17 Fahrten beginnen nicht im Juni 2026.
- **Zweite Quelle:** `taxi_zone_lookup.csv` von derselben Seite: Name und Bezirk der 263 Taxizonen, dazu 264
  „Unknown“ und 265 „Outside of NYC“. Den „Bezirk“ EWR nennen wir Flughafen Newark. Zweimal verknüpft, über
  `PULocationID` (Abholzone) und `DOLocationID` (Zielzone); ein `assert` prüft, dass keine Fahrt verloren geht oder
  doppelt vorkommt.
- **Ergebnis von `1_daten.py`:** Tabelle `fahrten` in `app_daten/projekt.db`: eine **Stichprobe von 100 000 Fahrten**
  aus den 2 703 656 bereinigten, 9 Spalten, keine fehlenden Werte. Flex-Fare-Fahrten sind entfernt: Ihr Preis kommt
  nicht vom Taxameter, und genau den Taxameterpreis schätzt unsere App. Was beim Bereinigen geändert wurde, steht in
  `app_daten/vorher_nachher.csv` und auf der Webseite im Kapitel Daten.

## Ablaufbild

![Ablauf](bilder/ablauf.png)

## Ergebnis

- **Modell:** Random Forest mit 50 Bäumen, höchstens 12 Ebenen tief (Karte 6): Mit Standardwerten rechnet er lange,
  und `modell.joblib` wird über 100 MB groß; so sind es 3 MB. Zeitlich getrennt, weil die App künftige Fahrten
  schätzt: nach der Abholzeit sortiert, gelernt mit den ersten 80 000 Fahrten, getestet mit den letzten 20 000 ab
  24. Juni, 16 Uhr, also knapp der letzten Woche. `trip_distance` und `tpep_dropoff_datetime` bleiben draußen: Vor
  der Fahrt kennt man sie noch nicht.
- **Testwerte (MAE):** lineare Regression 6,58 $, Random Forest 6,87 $, Baseline (immer der Mittelwert der
  Lerndaten) 11,63 $.
- **Warum der Random Forest:** Meist nimmt man das Modell mit dem kleinsten MAE, hier die lineare Regression. Sie
  trifft aber den Festpreis nicht: Fahrten mit dem JFK-Tarif kosten fast alle genau 70 $, das ist die waagrechte
  Linie bei 70 $ im Streudiagramm auf der Seite Zusammenhang. Für Midtown Center nach JFK Airport, Freitag 17 Uhr,
  sagt die lineare Regression 56,11 $ vorher, der Random Forest 71,49 $. Außerdem sagt die lineare Regression für 24
  der 20 000 Testfahrten einen negativen Preis vorher. Der Random Forest mittelt echte Preise aus den Lerndaten; so
  lernt er den Festpreis und bleibt immer über 0.
- **Für die Frage:** Vor der Fahrt kann die App einen Preis anzeigen, der im Mittel 6,87 $ danebenliegt; die
  Baseline liegt 11,63 $ daneben. Eine Fahrt kostet im Mittel 19,40 $, der Fehler ist also mehr als ein Drittel
  davon. Die App sollte deshalb nur einen ungefähren Preis zeigen, auf ganze Dollar gerundet: für Midtown Center
  nach JFK Airport „etwa 71 $“.

## Screenshots

Die Webseite hat links ein Menü mit drei Kapiteln, den Seiten 1 bis 3 aus dem Leitfaden: **Daten**,
**Erkenntnisse** und **Vorhersage**. Damit nichts gescrollt werden muss, verteilen sich Daten und Erkenntnisse auf
mehrere Bildschirme; jeder passt im Vollbild (Taste F11) auf 1280 × 720 Pixel.

![Kapitel Daten](bilder/seite1.png)
![Kapitel Erkenntnisse](bilder/seite2.png)
![Kapitel Vorhersage](bilder/seite3.png)

## Start

Alle Befehle im Ordner dieses Projekts ausführen, denn die Pfade im Code sind relativ. Getestet mit Python 3.12
und 3.14 unter Windows.

```
python -m pip install -r requirements.txt
python 1_daten.py
python 2_modell.py
streamlit run 3_app.py
```

`1_daten.py` lädt beim ersten Start die Rohdaten und schreibt `projekt.db` und `vorher_nachher.csv`. `2_modell.py`
schreibt `modell.joblib` und `testwerte.csv`. Beide zusammen laufen ein bis zwei Minuten. Liegen alle vier Dateien
schon in `app_daten/`, wie im ZIP aus Moodle, genügt `streamlit run 3_app.py`. Findet der Rechner `streamlit` nicht,
hilft `python -m streamlit run 3_app.py`.

Die Versionen in `requirements.txt` sind die, mit denen `modell.joblib` gespeichert wurde; `python -m pip freeze`
zeigt sie an. Nicht in der Abgabe verlangt: `.streamlit/config.toml` (größere Schrift für den Beamer, keine
Knöpfe für Entwickler) und `.gitignore` (nur für GitHub).

## KI

Code und Texte dieses Beispiels hat ein KI-Assistent (Claude) geschrieben, nach den Vorgaben des Kurses. Die Zahlen
auf der Webseite rechnet der Code selbst aus. Die Zahlen in dieser README stammen aus den Ausgaben von `1_daten.py`
und `2_modell.py`, von der Webseite und aus den Dateigrößen; was Flex Fare ist, steht bei der TLC.
