"""Team logos (src/ingest/logos.py): reading Liquipedia's {{TeamIcon}} output."""
from src.ingest.logos import file_key, icon_files

KC = ('<span class="team-template-team-icon"><span class="team-template-image-icon team-template-lightmode">'
      '[[File:Karmine Corp lightmode.png|100x50px|link=Karmine Corp|Karmine Corp]]</span>'
      '<span class="team-template-image-icon team-template-darkmode">[[File:Karmine Corp allmode.png|100x50px]]</span> </span>')
NRG = ('<span class="team-template-team-icon"><span class="team-template-image-icon">'
       '[[File:NRG 2024 allmode.png|100x50px|link=NRG|NRG]]</span> </span>')
DEFAULT = ('<span class="team-template-image-icon team-template-lightmode">[[File:Rocket League default lightmode.png]]</span>'
           '<span class="team-template-image-icon team-template-darkmode">[[File:Rocket League default darkmode.png]]</span>')


def test_icon_files():
    assert icon_files(KC) == ("Karmine Corp lightmode.png", "Karmine Corp allmode.png")
    assert icon_files(NRG) == ("NRG 2024 allmode.png", "NRG 2024 allmode.png")
    assert icon_files(DEFAULT) == (None, None)            # Liquipedia's placeholder is not a logo
    assert icon_files("Template:TeamIcon/nobody") == (None, None)
    assert file_key("Gen.G Mobil1 Racing 2023 lightmode.png") == "Gen.G_Mobil1_Racing_2023_lightmode.webp"
