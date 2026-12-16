-- Nur-Lese-Benutzer für Looker Studio (einmal im Supabase SQL Editor ausführen).
-- Vorher HIER_DEIN_PASSWORT ersetzen: nur Buchstaben und Zahlen, mindestens 20 Zeichen.
-- Das echte Passwort nie in Git speichern.
-- Tabellenliste = TABLEAU_TABLES in pipeline/src/db_sync.py; db_sync.py setzt die
-- Leserechte bei jedem Lauf neu, falls eine Tabelle neu angelegt wurde.
BEGIN;

CREATE ROLE looker_readonly LOGIN PASSWORD 'HIER_DEIN_PASSWORT';
ALTER ROLE looker_readonly SET default_transaction_read_only = on;
GRANT USAGE ON SCHEMA public TO looker_readonly;

DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY[
    'player_scores_all_seasons_long',
    'player_scores_agg_by_player',
    'player_sofa_metrics',
    'player_market_values',
    'squad_scores_all_seasons',
    'big5_table_all_seasons'
  ] LOOP
    EXECUTE format('GRANT SELECT ON public.%I TO looker_readonly', t);
    EXECUTE format('DROP POLICY IF EXISTS looker_readonly_select ON public.%I', t);
    EXECUTE format('CREATE POLICY looker_readonly_select ON public.%I '
                   'FOR SELECT TO looker_readonly USING (true)', t);
  END LOOP;
END $$;

COMMIT;
