# 3_app.py · Taxi: Webseite mit drei Seiten – Daten, Erkenntnisse, Vorhersage
# Start im Projektordner:  streamlit run 3_app.py

import sqlite3

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

TABELLE = "fahrten"                                            # der Name der Tabelle in projekt.db
MERKMALE = ["stunde", "wochentag", "abholzone", "zielzone"]    # wie in 2_modell.py
GEWAEHLT = "Random Forest"                                     # das Modell in modell.joblib, Name wie in testwerte.csv
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]   # 0 = Montag

GRAU = "#b4b4b4"        # alles, was nur zum Vergleich da ist
ROT = "#b03a2e"         # das, worauf es ankommt
SCHRIFT = 16            # Schriftgröße in den Grafiken, gut lesbar am Beamer

st.set_page_config(page_title="Taxi · Fahrpreis", layout="wide")


@st.cache_data              # nur einmal lesen, nicht bei jedem Klick
def lade_daten():
    verbindung = sqlite3.connect("app_daten/projekt.db")
    daten = pd.read_sql(f"SELECT * FROM {TABELLE}", verbindung)
    verbindung.close()
    return daten


@st.cache_resource          # das Modell nur einmal laden
def lade_modell():
    return joblib.load("app_daten/modell.joblib")


def zahl(x, stellen=0):
    """Zahl im deutschen Format: 100000 → '100 000', 15.73 → '15,73'"""
    return f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",")


# ====================================================================== Seite 1 · Daten
def seite_daten():
    daten = lade_daten()
    st.title("Welchen Fahrpreis zeigen wir vor der Fahrt an?")
    st.markdown(f"**Für wen:** den Betreiber einer Taxi-App in New York · "
                f"**Daten:** {zahl(len(daten))} Fahrten der gelben Taxis im Juni 2026, eine Stichprobe · "
                f"**Vorhersage:** Fahrpreis laut Taxameter in Dollar, schon vor der Fahrt")
    st.subheader("Ablauf")
    st.image("bilder/ablauf.png", width=1000)
    st.subheader("Vorher – nachher")
    st.table(pd.read_csv("app_daten/vorher_nachher.csv"), hide_index=True)


# ====================================================================== Seite 2 · Erkenntnisse
def seite_erkenntnisse():
    alle = lade_daten()
    st.title("Erkenntnisse")

    # Filter: der Bezirk, in dem die Fahrt beginnt. Eine andere Spalte als im Vergleich links (Zielbezirk),
    # sonst bliebe dort nur ein Balken. Nur die drei häufigsten Bezirke: In den übrigen beginnen nur wenige Fahrten
    bezirke = alle["abholbezirk"].value_counts().index[:3].tolist()
    filter_spalte, anzahl_spalte = st.columns([1, 2], vertical_alignment="bottom")
    with filter_spalte:
        wahl = st.selectbox("Abholbezirk", ["alle Bezirke"] + bezirke)
    daten = alle if wahl == "alle Bezirke" else alle[alle["abholbezirk"] == wahl]
    with anzahl_spalte:
        st.markdown(f"**{zahl(len(daten))} Fahrten** in den Grafiken")
    insgesamt = daten["fare_amount"].mean()

    links, rechts = st.columns(2, gap="large")
    with links:
        # Vergleich: mittlerer Fahrpreis je Zielbezirk, nur Bezirke mit mindestens 20 Fahrten
        je_bezirk = daten.groupby("zielbezirk").agg(fahrten=("fare_amount", "count"),
                                                    preis=("fare_amount", "mean")).reset_index()
        je_bezirk = je_bezirk[je_bezirk["fahrten"] >= 20].sort_values("preis")   # Plotly zeichnet von unten nach oben
        oben = je_bezirk.iloc[-1]
        fig = px.bar(je_bezirk, x="preis", y="zielbezirk", orientation="h",
                     title=f"Fahrten mit Ziel {oben['zielbezirk']} kosten im Mittel {zahl(oben['preis'], 2)} $,<br>"
                           f"alle Fahrten {zahl(insgesamt, 2)} $",
                     labels={"preis": "mittlerer Fahrpreis in $", "zielbezirk": "Zielbezirk"})
        farben = [ROT if b == oben["zielbezirk"] else GRAU for b in je_bezirk["zielbezirk"]]
        fig.update_traces(marker_color=farben, texttemplate="%{x:.2f} $",      # Wert im Balken, nicht auf der Linie
                          textposition="inside", insidetextanchor="end",
                          textfont_color=["white" if f == ROT else "#2b2b2b" for f in farben])
        # Mittelwert aller Fahrten als Linie, hinter den Balken (layer="below"): So streicht sie keine Werte durch
        fig.add_vline(x=insgesamt, line_dash="dash", line_color="#555555", line_width=2, layer="below",
                      annotation_text=f"alle {zahl(insgesamt, 2)} $", annotation_position="bottom right")
        fig.update_layout(font_size=SCHRIFT, separators=", ", height=640)
        st.plotly_chart(fig)

    with rechts:
        # Verteilung: Fahrpreis. Über 100 $ kosten nur wenige Fahrten, sie kommen mit in den letzten Balken
        haelfte = daten["fare_amount"].median()
        neun_von_zehn = daten["fare_amount"].quantile(0.9)
        fig = px.histogram(x=daten["fare_amount"].clip(upper=100),
                           title=f"Die Hälfte der Fahrten kostet höchstens {zahl(haelfte, 2)} $,<br>"
                                 f"9 von 10 höchstens {zahl(neun_von_zehn, 2)} $")
        fig.update_traces(xbins=dict(start=0, end=102, size=2), marker_color=GRAU)       # ein Balken je 2 $
        fig.update_xaxes(title_text="Fahrpreis in $ (alles ab 100 $ im letzten Balken)")
        fig.update_yaxes(title_text="Fahrten", tickformat=",")
        fig.add_vline(x=haelfte, line_color=ROT, line_width=3, annotation_text=f"Hälfte: {zahl(haelfte, 2)} $",
                      annotation_font_color=ROT)
        fig.add_vline(x=neun_von_zehn, line_color=ROT, line_width=3, line_dash="dash",
                      annotation_text=f"9 von 10: {zahl(neun_von_zehn, 2)} $", annotation_font_color=ROT)
        fig.update_layout(font_size=SCHRIFT, separators=", ", height=310)
        st.plotly_chart(fig)

        # Zusammenhang: Strecke und Fahrpreis. Gezeichnet werden 3 000 zufällige Fahrten, sonst wird es ein Klecks.
        # Die Mittelwerte im Titel kommen aus allen Fahrten, geteilt am Median der Strecke
        probe = daten.sample(min(3000, len(daten)), random_state=0)
        grenze = daten["trip_distance"].median()
        lang = daten[daten["trip_distance"] > grenze]["fare_amount"].mean()
        kurz = daten[daten["trip_distance"] <= grenze]["fare_amount"].mean()
        fig = px.scatter(probe, x="trip_distance", y="fare_amount", opacity=0.4,
                         title=f"Die längere Hälfte der Fahrten (über {zahl(grenze, 2)} Meilen)<br>"
                               f"kostet im Mittel {zahl(lang, 2)} $, die kürzere {zahl(kurz, 2)} $",
                         labels={"trip_distance": f"Strecke in Meilen ({zahl(len(probe))} zufällige Fahrten)",
                                 "fare_amount": "Fahrpreis in $"})
        fig.update_traces(marker_color=ROT)
        fig.add_vline(x=grenze, line_dash="dash", line_color="#555555", line_width=2,
                      annotation_text=f"Hälfte: {zahl(grenze, 2)} Meilen", annotation_position="top right")
        fig.update_layout(font_size=SCHRIFT, separators=", ", height=310)
        st.plotly_chart(fig)


# ====================================================================== Seite 3 · Vorhersage
def seite_vorhersage():
    daten = lade_daten()
    modell = lade_modell()
    testwerte = pd.read_csv("app_daten/testwerte.csv")
    st.title("Vorhersage: Was kostet die Fahrt?")
    st.write("Das Modell schätzt den Fahrpreis laut Taxameter, ohne Zuschläge, Maut und Trinkgeld, "
             "aus vier Angaben, die vor der Fahrt feststehen: Wochentag, Stunde, Abholzone, Zielzone.")

    links, rechts = st.columns(2, gap="large")
    with links:
        st.subheader("Angaben vor der Fahrt")
        name = st.selectbox("Wochentag", WOCHENTAGE, index=4)
        tag = WOCHENTAGE.index(name)                          # 0 = Montag, wie in projekt.db
        stunde = st.slider("Stunde (17 = 17 bis 18 Uhr)", 0, 23, 17)
        abholzonen = sorted(daten["abholzone"].dropna().unique())       # alle Zonen aus den Daten, alphabetisch
        zielzonen = sorted(daten["zielzone"].dropna().unique())
        abholzone = st.selectbox("Abholzone", abholzonen, index=abholzonen.index("Midtown Center"))
        zielzone = st.selectbox("Zielzone", zielzonen, index=zielzonen.index("JFK Airport"))

    eingabe = pd.DataFrame([{"stunde": stunde, "wochentag": tag, "abholzone": abholzone, "zielzone": zielzone}])
    # Die Eingabe braucht dieselben 0/1-Spalten wie beim Lernen: an die Daten anhängen, get_dummies, letzte Zeile.
    # Das passt, weil 2_modell.py die 0/1-Spalten aus denselben Zeilen gebildet hat (projekt.db hat keine Lücken)
    X_eingabe = pd.get_dummies(pd.concat([daten[MERKMALE], eingabe])).tail(1)
    preis = modell.predict(X_eingabe)[0]

    gewaehlt = testwerte[testwerte["Modell"] == GEWAEHLT].iloc[0]
    baseline = testwerte[testwerte["Modell"].str.startswith("Baseline")].iloc[0]
    with rechts:
        st.subheader("Vorhersage")
        st.metric(f"Fahrpreis laut {GEWAEHLT}", f"etwa {zahl(preis)} $")
        st.write(f"Auf den Testdaten liegt das Modell im Mittel {zahl(gewaehlt['MAE'], 2)} $ daneben, "
                 f"die Baseline {zahl(baseline['MAE'], 2)} $. Deshalb zeigt die App den Preis nur auf ganze "
                 f"Dollar gerundet.")
        st.subheader("Testwerte")
        anzeige = testwerte.rename(columns={"MAE": "MAE in $"})
        anzeige["MAE in $"] = anzeige["MAE in $"].map(lambda x: zahl(x, 2))
        st.table(anzeige, hide_index=True)
        st.write("MAE: So viele Dollar liegt eine Vorhersage im Mittel daneben. Getestet mit den letzten 20 % der "
                 "Fahrten, ab 24. Juni, 16 Uhr; gelernt mit allen Fahrten davor.")
        st.write("Warum der Random Forest? Die lineare Regression liegt im Mittel etwas weniger daneben. Den "
                 "Festpreis von 70 $ zwischen Manhattan und dem Flughafen JFK trifft sie aber nicht, und für "
                 "manche Fahrten sagt sie negative Preise vorher.")


# ====================================================================== Navigation: drei Seiten
seite = st.navigation([st.Page(seite_daten, title="Daten", default=True),
                       st.Page(seite_erkenntnisse, title="Erkenntnisse", url_path="erkenntnisse"),
                       st.Page(seite_vorhersage, title="Vorhersage", url_path="vorhersage")],
                      position="top")
seite.run()
