"""Generate the original, locally hosted journal illustrations."""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "assets/img/journal"
OUT.mkdir(parents=True, exist_ok=True)
navy, teal, gold, sage, clay, paper = "#18364a", "#588c89", "#d4a449", "#d8dfd3", "#c77f68", "#f4efe4"

def path(d, fill="none", stroke=navy, width=3):
    return f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>'

def circle(x, y, r, fill, stroke="none"):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2.5"/>'

blob = path("M48 143 C39 75 110 35 180 42 C263 31 317 95 307 174 C321 240 241 290 161 276 C84 281 37 220 48 143Z", sage, "none")
book = path("M115 69 L242 55 L270 233 L142 251 Z", gold) + path("M85 76 L216 59 L242 244 L110 261 Z", navy) + path("M95 84 L209 70 L232 235 L117 250 Z", "none", gold, 1.5)
orbit = circle(164, 180, 22, "none", gold) + path("M142 181 Q166 149 186 179 Q161 208 142 181Z M156 160 Q181 181 163 202 Q142 178 156 160Z", "none", gold, 1.5)
cup = path("M232 208 Q258 200 282 208 L278 230 Q258 246 237 231Z", paper) + path("M282 210 Q305 204 300 220 Q295 227 280 224", "none") + path("M244 219 L254 211 L264 222 L273 214", "none", teal, 2)
network = "".join(path(f"M{x} {y} L{a} {b}", "none", teal, 2) for x,y,a,b in [(100,120,165,94),(165,94,220,135),(100,120,157,167),(157,167,220,135),(157,167,211,202)]) + "".join(circle(x,y,7,paper,teal) for x,y in [(100,120),(165,94),(220,135),(157,167),(211,202)])
laptop = path("M64 89 L245 89 L245 211 L64 211Z", navy) + path("M73 98 L236 98 L236 201 L73 201Z", paper) + path("M64 211 L245 211 L274 230 Q162 241 36 230Z", teal) + network + cup
icons = {
    "book": path("M70 95 Q116 77 176 105 Q234 77 280 95 L280 216 Q232 200 176 229 Q115 200 70 216Z", paper) + path("M176 105 L176 229 M88 120 Q125 108 157 128 M195 128 Q231 108 260 120", "none", teal),
    "writing": path("M95 72 L228 72 L228 242 L95 242Z", paper) + path("M115 103 L205 103 M115 122 L194 122 M115 141 L174 141", "none", teal) + path("M174 205 L241 113 L257 126 L190 218Z", gold),
    "roadmap": path("M65 97 L130 77 L205 104 L278 79 L278 216 L205 241 L130 215 L65 238Z", paper) + path("M130 77 L130 215 M205 104 L205 241 M86 181 Q145 132 189 166 T257 121", "none", teal),
    "agents": path("M94 111 Q94 95 113 95 L232 95 Q250 95 250 114 L250 195 Q250 215 231 215 L112 215 Q94 215 94 195Z", paper) + path("M171 95 L171 73", "none") + circle(171,65,8,gold,navy) + circle(135,148,13,teal,navy) + circle(210,148,13,teal,navy) + path("M145 187 L201 187", "none"),
    "retrieval": path("M83 76 L199 76 L199 207 L83 207Z", paper) + path("M101 103 L178 103 M101 123 L160 123 M101 143 L145 143", "none", teal) + circle(209,166,43,paper,navy) + path("M238 197 L270 232", "none", navy, 9),
    "production": path("M85 84 L260 84 L260 124 L85 124Z M85 139 L260 139 L260 179 L85 179Z M85 194 L260 194 L260 234 L85 234Z", paper) + "".join(circle(105,y,5,teal) for y in (104,159,214)) + path("M160 104 L238 104 M160 159 L238 159 M160 214 L238 214", "none", gold),
    "embeddings": network + circle(99,120,17,"none",teal) + circle(220,135,19,"none",gold),
    "evaluation": path("M96 80 L246 80 L246 235 L96 235Z", paper) + path("M119 125 L134 140 L160 110 M119 181 L134 195 L160 165 M178 128 L224 128 M178 184 L224 184", "none", teal),
    "security": path("M172 70 L252 101 L240 177 Q218 214 172 245 Q120 214 103 177 L92 101Z", paper) + path("M138 153 L161 177 L207 123", "none", teal, 6),
    "models": network, "inference": network + path("M245 100 L276 100 L258 133 L282 133 L247 174", "none", gold, 5),
    "tools": path("M103 218 L204 117 Q190 78 231 71 L219 96 L241 111 L265 96 Q266 137 227 136 L125 238Z", gold),
    "multimodal": path("M75 91 L218 91 L218 202 L75 202Z", paper) + circle(111,120,13,gold) + path("M85 183 L125 143 L152 167 L182 133 L210 182Z", teal) + path("M230 116 L230 180 M246 129 L246 167 M261 140 L261 158", "none", clay, 5),
}
cover_title = '<g transform="rotate(-7 151 115)" fill="#f4efe4" font-family="Georgia,serif"><text x="109" y="106" font-size="8" fill="#d4a449">FIELD GUIDE</text><text x="109" y="125" font-size="15" font-weight="bold">LLM Engineering</text><text x="109" y="143" font-size="15" font-weight="bold">in Action</text></g>'
for name, art in {"cover": book+cover_title+orbit+cup, "engineering": laptop, **icons}.items():
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 350 320">{blob}{art}{path("M42 96 L47 85 L52 96 L63 101 L52 106 L47 117 L42 106 L31 101Z", gold, "none")}</svg>\n'
    (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")
