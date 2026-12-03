# 3_app.py · Taxi: die Webseite mit den drei Seiten aus dem Leitfaden, in der einfachsten Form
# Links ein Menü mit drei Kapiteln: Daten (Seite 1), Erkenntnisse (Seite 2), Vorhersage (Seite 3). Damit nichts
# gescrollt werden muss, verteilen sich Seite 1 und Seite 2 auf mehrere Bildschirme.
# Start im Projektordner:  streamlit run 3_app.py

import sqlite3

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

FRAGE = "Welchen Fahrpreis zeigen wir vor der Fahrt an?"       # die Frage des Projekts, wie in der README
TABELLE = "fahrten"                                            # der Name der Tabelle in projekt.db
MERKMALE = ["stunde", "wochentag", "abholzone", "zielzone"]    # wie in 2_modell.py
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]   # 0 = Montag
MINDESTENS = 20         # Bezirke mit weniger Fahrten zeigt die Grafik nicht: Bei so wenigen entscheidet der Zufall
BEREINIGT = 6           # die ersten sechs Zeilen der Vorher-nachher-Tabelle gehören zum Bereinigen
HOEHE = 330             # Höhe der Grafiken: Filter und Grafik passen zusammen auf einen Bildschirm

st.set_page_config(page_title="Taxi · Fahrpreis", layout="wide")


def lade_daten():
    verbindung = sqlite3.connect("app_daten/projekt.db")
    daten = pd.read_sql(f"SELECT * FROM {TABELLE}", verbindung)
    verbindung.close()
    return daten


def zahl(x, stellen=0):
    """Zahl im deutschen Format: 100000 → '100 000', 15.73 → '15,73'"""
    return f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",")


# ====================================================================== Seite 1 · Daten
# Die Frage, das Ablaufbild und die Vorher-nachher-Tabelle; die Tabelle auf zwei Bildschirmen
def seite_ablauf():
    st.title(FRAGE)
    st.image("bilder/ablauf.png")


def seite_bereinigen():
    st.title("Vorher – nachher: bereinigt")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv").iloc[:BEREINIGT], hide_index=True)


def seite_verknuepfen():
    st.title("Vorher – nachher: verknüpft und gespeichert")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv").iloc[BEREINIGT:], hide_index=True)


# ====================================================================== Seite 2 · Erkenntnisse
# Drei Grafiken, je ein Bildschirm, alle mit demselben Filter. Der Titel jeder Grafik ist ein Satz mit dem Ergebnis,
# ausgerechnet aus den gefilterten Daten
def gefilterte_daten():
    """Filter: der Bezirk, in dem die Fahrt beginnt, die drei häufigsten. Eine andere Spalte als im Vergleich
    (Zielbezirk), sonst bliebe dort nur ein Balken."""
    alle = lade_daten()
    bezirke = alle["abholbezirk"].value_counts().index[:3].tolist()
    wahl = st.selectbox("Abholbezirk", ["Alle"] + bezirke)
    daten = alle if wahl == "Alle" else alle[alle["abholbezirk"] == wahl]
    st.markdown(f"**{zahl(len(daten))} Fahrten** in der Grafik")
    return daten


def seite_vergleich():
    st.title("Vergleich")
    daten = gefilterte_daten()
    # Mittlerer Fahrpreis je Zielbezirk
    je_bezirk = daten.groupby("zielbezirk")["fare_amount"].agg(["count", "mean"]).reset_index()
    je_bezirk = je_bezirk[je_bezirk["count"] >= MINDESTENS]
    oben = je_bezirk.sort_values("mean").iloc[-1]                  # der Bezirk mit dem höchsten Mittelwert
    fig = px.bar(je_bezirk, x="mean", y="zielbezirk", orientation="h", height=HOEHE,
                 title=f"Fahrten mit Ziel {oben['zielbezirk']} kosten im Mittel {zahl(oben['mean'], 2)} $",
                 labels={"mean": "mittlerer Fahrpreis in $", "zielbezirk": "Zielbezirk"})
    st.plotly_chart(fig)


def seite_verteilung():
    st.title("Verteilung")
    daten = gefilterte_daten()
    haelfte = daten["fare_amount"].median()
    # Über 100 $ kosten nur wenige Fahrten: clip legt sie in den letzten Balken, sonst wird die Achse sehr lang
    fig = px.histogram(x=daten["fare_amount"].clip(upper=100), nbins=50, height=HOEHE,
                       title=f"Die Hälfte der Fahrten kostet höchstens {zahl(haelfte, 2)} $")
    fig.update_xaxes(title="Fahrpreis in $ (alles über 100 $ im letzten Balken)")
    fig.update_yaxes(title="Fahrten")
    st.plotly_chart(fig)


def seite_zusammenhang():
    st.title("Zusammenhang")
    daten = gefilterte_daten()
    # Gezeichnet werden 3 000 zufällige Fahrten, sonst wird es ein Klecks. Der Titel rechnet mit allen Fahrten:
    # Wer weiter fährt als die Hälfte der Fahrten, gegen den Rest
    probe = daten.sample(min(3000, len(daten)), random_state=0)
    grenze = daten["trip_distance"].median()
    lang = daten[daten["trip_distance"] > grenze]["fare_amount"].mean()
    kurz = daten[daten["trip_distance"] <= grenze]["fare_amount"].mean()
    fig = px.scatter(probe, x="trip_distance", y="fare_amount", opacity=0.4, height=HOEHE,
                     title=f"Fahrten über {zahl(grenze, 2)} Meilen kosten im Mittel {zahl(lang, 2)} $, "
                           f"kürzere {zahl(kurz, 2)} $",
                     labels={"trip_distance": "Strecke in Meilen", "fare_amount": "Fahrpreis in $"})
    st.plotly_chart(fig)


# ====================================================================== Seite 3 · Vorhersage
# Eingabefelder, die Vorhersage von modell.joblib und die Testwerte
def seite_fahrpreis():
    daten = lade_daten()
    modell = joblib.load("app_daten/modell.joblib")
    st.title("Was kostet die Fahrt?")
    abholzonen = sorted(daten["abholzone"].unique())                # alle Zonen aus den Daten, alphabetisch
    zielzonen = sorted(daten["zielzone"].unique())
    links, mitte, rechts = st.columns(3)                            # die Auswahlfelder in einer Reihe
    abholzone = links.selectbox("Abholzone", abholzonen, index=abholzonen.index("Midtown Center"))
    zielzone = mitte.selectbox("Zielzone", zielzonen, index=zielzonen.index("JFK Airport"))
    name = rechts.selectbox("Wochentag", WOCHENTAGE, index=4)
    tag = WOCHENTAGE.index(name)                                    # 0 = Montag, wie in projekt.db
    stunde = st.slider("Stunde (17 = 17 bis 18 Uhr)", 0, 23, 17)

    eingabe = pd.DataFrame([{"stunde": stunde, "wochentag": tag, "abholzone": abholzone, "zielzone": zielzone}])
    # Die Eingabe braucht dieselben 0/1-Spalten wie beim Lernen: an die Daten anhängen, get_dummies, letzte Zeile.
    # Das passt, weil 2_modell.py die 0/1-Spalten aus denselben Zeilen gebildet hat (projekt.db hat keine Lücken)
    X_eingabe = pd.get_dummies(pd.concat([daten[MERKMALE], eingabe])).tail(1)
    preis = modell.predict(X_eingabe)[0]
    st.subheader(f"Fahrpreis laut Random Forest: {zahl(preis, 2)} $")

    st.subheader("Testwerte")
    st.table(pd.read_csv("app_daten/testwerte.csv"), hide_index=True)


# ====================================================================== Menü links: drei Kapitel
seite = st.navigation({"Daten": [st.Page(seite_ablauf, title="Frage und Ablauf", default=True),
                                 st.Page(seite_bereinigen, title="Bereinigen", url_path="bereinigen"),
                                 st.Page(seite_verknuepfen, title="Verknüpfen", url_path="verknuepfen")],
                       "Erkenntnisse": [st.Page(seite_vergleich, title="Vergleich", url_path="vergleich"),
                                        st.Page(seite_verteilung, title="Verteilung", url_path="verteilung"),
                                        st.Page(seite_zusammenhang, title="Zusammenhang", url_path="zusammenhang")],
                       "Vorhersage": [st.Page(seite_fahrpreis, title="Fahrpreis", url_path="fahrpreis")]})
seite.run()
