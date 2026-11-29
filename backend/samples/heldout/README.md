# Unseen RAVDESS clips for the studio

Twelve clips from RAVDESS actors 21 to 24, listed in `backend/app/heldout.py`.
The live voice model (`python -m app.voice`) trains on actors 01 to 18 plus
CREMA-D and tunes on actors 19 and 20 plus nine CREMA-D speakers, so these four
actors are never seen in training or tuning. CREMA-D is not offered here
because every CREMA-D speaker is in the shipped model's training or tuning set.

Fill this folder from any RAVDESS copy:

    cd backend
    python -m app.heldout --copy-from /path/to/audio_speech_actors_01-24

Audio: Livingstone SR, Russo FA (2018). The Ryerson Audio-Visual Database of
Emotional Speech and Song (RAVDESS). Zenodo, doi:10.5281/zenodo.1188976.
Licensed CC BY-NC-SA 4.0; used here for non-commercial course work.
