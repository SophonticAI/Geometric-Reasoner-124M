extends Control

const BLACK := Color("#000000")
const PANEL := Color("#070b12")
const PANEL_2 := Color("#0b111b")
const WHITE := Color("#eef4ff")
const MUTED := Color("#718095")
const VIOLET := Color("#765cff")
const CYAN := Color("#56dfff")
const RULE := Color(0.42, 0.56, 0.72, 0.22)

const STARTS := ["v","n","tr","pl","m","gl","s","dr","k","z","f","br","qu","wr","p","sn","j","l","cr","b"]
const ENDS := ["ell","orb","ess","off","ott","imp","orn","ant","ilk","elm","aff","inn","ark","oss","enn","orp","ett","ind","ask","urr"]
const TRAITS := ["luminous","gentle","quiet","amber","swift","floral","round","warm","happy","fruity","red","orange","large","liquid","shy","mean","hot","bright","calm","soft"]
const COLORS := [Color("#765cff"),Color("#ff604a"),Color("#25d2a5"),Color("#ffb52e"),Color("#3692ff"),Color("#e34fad"),Color("#a7d743"),Color("#ad72ff")]

var font: Font
var nouns: Array[String] = []
var hops := 2
var distractors := 2
var seed := 0
var puzzle := {}
var hops_slider: HSlider
var distractor_slider: HSlider
var canonical_text: RichTextLabel
var perturbed_text: RichTextLabel

func _ready() -> void:
	font = ThemeDB.fallback_font
	for ending in ENDS:
		for start in STARTS:
			nouns.append(start + ending)
	_build_controls()
	_regenerate()
	resized.connect(queue_redraw)

func _build_controls() -> void:
	hops_slider = _make_slider(Vector2(75, 520), Vector2(560, 32), 1, 12, hops)
	hops_slider.value_changed.connect(func(value: float): hops = int(value); _regenerate())
	distractor_slider = _make_slider(Vector2(805, 520), Vector2(560, 32), 0, 40, distractors)
	distractor_slider.value_changed.connect(func(value: float): distractors = int(value); _regenerate())

	var new_button := Button.new()
	new_button.text = "NEW PUZZLE  ↗"
	new_button.position = Vector2(1202, 32)
	new_button.size = Vector2(164, 40)
	new_button.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	new_button.add_theme_font_size_override("font_size", 12)
	new_button.add_theme_color_override("font_color", CYAN)
	new_button.add_theme_stylebox_override("normal", _button_style(Color(0.03,0.05,0.09,0.9), Color(CYAN,0.4)))
	new_button.add_theme_stylebox_override("hover", _button_style(Color(CYAN,0.12), CYAN))
	new_button.pressed.connect(func(): seed += 1; _regenerate())
	add_child(new_button)

	canonical_text = _make_premise_text(Vector2(66, 677), Vector2(550, 140))
	perturbed_text = _make_premise_text(Vector2(824, 677), Vector2(550, 140))

func _make_slider(position: Vector2, dimensions: Vector2, minimum: int, maximum: int, value: int) -> HSlider:
	var slider := HSlider.new()
	slider.position = position
	slider.size = dimensions
	slider.min_value = minimum
	slider.max_value = maximum
	slider.step = 1
	slider.value = value
	slider.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	slider.add_theme_icon_override("grabber", _slider_knob(VIOLET))
	slider.add_theme_icon_override("grabber_highlight", _slider_knob(CYAN))
	var track := StyleBoxFlat.new()
	track.bg_color = Color(0.24,0.29,0.38,0.55)
	track.set_corner_radius_all(3)
	slider.add_theme_stylebox_override("slider", track)
	var filled := track.duplicate()
	filled.bg_color = VIOLET
	slider.add_theme_stylebox_override("grabber_area", filled)
	add_child(slider)
	return slider

func _slider_knob(color: Color) -> GradientTexture2D:
	var gradient := Gradient.new()
	gradient.colors = PackedColorArray([Color.WHITE, color])
	var texture := GradientTexture2D.new()
	texture.gradient = gradient
	texture.width = 24
	texture.height = 24
	texture.fill = GradientTexture2D.FILL_RADIAL
	return texture

func _make_premise_text(position: Vector2, dimensions: Vector2) -> RichTextLabel:
	var label := RichTextLabel.new()
	label.position = position
	label.size = dimensions
	label.bbcode_enabled = true
	label.fit_content = false
	label.scroll_active = true
	label.add_theme_font_size_override("normal_font_size", 15)
	label.add_theme_color_override("default_color", Color("#cbd5e4"))
	label.add_theme_constant_override("line_separation", 4)
	label.add_theme_stylebox_override("normal", StyleBoxEmpty.new())
	add_child(label)
	return label

func _regenerate() -> void:
	puzzle = _make_puzzle(hops, distractors, seed)
	if canonical_text:
		canonical_text.text = _premises_bbcode(puzzle.canonical, -1)
		perturbed_text.text = _premises_bbcode(puzzle.perturbed, puzzle.changed_index)
	queue_redraw()

func _make_puzzle(hop_count: int, distractor_count: int, puzzle_seed: int) -> Dictionary:
	var offset := posmod(puzzle_seed * 29 + hop_count * 11 + distractor_count * 5, nouns.size())
	var take := func(index: int) -> String: return nouns[posmod(offset + index * 17, nouns.size())]
	var categories: Array[String] = []
	for i in range(hop_count + 1): categories.append(take.call(i))
	var subject: String = take.call(hop_count + 2)
	var target: String = TRAITS[posmod(puzzle_seed + hop_count + distractor_count, TRAITS.size())]
	var premises: Array[Dictionary] = []
	premises.append({"text":_cap(subject)+" is a "+categories[0]+".","from":subject,"to":categories[0],"kind":"path","negative":false})
	for i in range(hop_count):
		premises.append({"text":_relation(categories[i],categories[i+1],puzzle_seed+i),"from":categories[i],"to":categories[i+1],"kind":"path","negative":false})
	premises.append({"text":_relation(categories[hop_count],target,puzzle_seed+hop_count),"from":categories[hop_count],"to":target,"kind":"path","negative":false,"terminal":true})
	var available_traits: Array = TRAITS.filter(func(t): return t != target)
	var cursor := hop_count + 5
	for branch in range(distractor_count):
		var attached := branch % 5 != 4
		var length := 1 + posmod(branch + puzzle_seed, 3)
		var from: String = categories[posmod(branch*3+puzzle_seed,categories.size())] if attached else take.call(cursor)
		if not attached: cursor += 1
		for step in range(length):
			var last := step == length - 1
			var to: String = available_traits[posmod(branch*5+step+puzzle_seed,available_traits.size())] if last else take.call(cursor)
			if not last: cursor += 1
			var negative := last and posmod(branch+puzzle_seed,4)==0
			premises.append({"text":_relation(from,to,branch+step+1,negative),"from":from,"to":to,"kind":"distractor","negative":negative})
			from = to
	_shuffle(premises, puzzle_seed*31+hop_count*7+distractor_count*13)
	var canonical: Array[String] = []
	var edges: Array[Dictionary] = []
	var changed_index := -1
	for i in range(premises.size()):
		canonical.append(premises[i].text)
		edges.append(premises[i])
		if premises[i].get("terminal",false): changed_index=i
	var perturbed := canonical.duplicate()
	perturbed[changed_index] = _relation(categories[hop_count],target,puzzle_seed+hop_count,true)
	return {"canonical":canonical,"perturbed":perturbed,"changed_index":changed_index,"edges":edges,"subject":subject,"target":target,"question":"True or false: "+_cap(subject)+" is "+target+"."}

func _shuffle(items: Array[Dictionary], salt: int) -> void:
	for i in range(items.size()-1,0,-1):
		var j := posmod(salt*(i+3)+i*i*7+13,i+1)
		var temporary=items[i];items[i]=items[j];items[j]=temporary

func _relation(from: String, to: String, variant: int, negative: bool=false) -> String:
	var object := ("not " if negative else "")+to if to in TRAITS else "a "+to
	if posmod(variant,3)==0:return "Every "+from+" is "+object+"."
	if posmod(variant,3)==1:return _cap(from)+"s are "+object+"."
	return "Each "+from+" is "+object+"."

func _premises_bbcode(lines: Array[String], changed: int) -> String:
	var result := ""
	for i in range(lines.size()):
		var line := "%02d   %s" % [i+1, lines[i]]
		result += ("[color=#9a7fff]▌ "+line+"[/color]" if i==changed else "   "+line)+"\n"
	return result

func _draw() -> void:
	var sf: float = min(size.x/1440.0,size.y/900.0)
	var origin := (size-Vector2(1440,900)*sf)*0.5
	draw_set_transform(origin,0,Vector2.ONE*sf)
	draw_rect(Rect2(0,0,1440,900),BLACK)
	_draw_background()
	_draw_header()
	_draw_topology()
	_draw_controls()
	_draw_cards()
	draw_set_transform(Vector2.ZERO,0,Vector2.ONE)

func _draw_background() -> void:
	for x in range(0,1441,90):draw_line(Vector2(x,0),Vector2(x,900),Color(0.25,0.55,0.8,0.025),1)
	for y in range(0,901,90):draw_line(Vector2(0,y),Vector2(1440,y),Color(0.25,0.55,0.8,0.025),1)
	draw_circle(Vector2(860,290),540,Color(0.08,0.15,0.3,0.08))

func _draw_header() -> void:
	draw_circle(Vector2(68,52),18,Color("#171f31"));_text("S",Vector2(62,59),17,WHITE)
	_text("SOPHONTIC LAB",Vector2(98,57),14,WHITE)
	_center_text("EXPERIMENT 01   ·   PERTURBATION PARADIGM",Vector2(720,57),11,MUTED,1.5)
	draw_line(Vector2(42,91),Vector2(1398,91),RULE,1)

func _draw_topology() -> void:
	draw_style_box(_panel(PANEL,18,RULE),Rect2(42,105,1356,370))
	_text("CANONICAL · VISUAL ENCODING",Vector2(66,139),10,VIOLET)
	_text("Puzzle topology",Vector2(66,169),25,WHITE)
	var variables := _variables()
	_text("%d VARIABLES · %d RELATIONS" % [variables.size(),puzzle.edges.size()],Vector2(1170,153),10,MUTED)
	draw_line(Vector2(42,184),Vector2(1398,184),RULE,1)
	draw_line(Vector2(308,184),Vector2(308,475),RULE,1)
	_text("ICON KEY",Vector2(66,211),10,VIOLET)
	_text("CANONICAL PREMISE GRAPH · BOUNDED LAYOUT",Vector2(332,211),10,VIOLET)
	var icon_positions := {}
	for i in range(variables.size()):
		var col:=i%3;var row:=i/3
		var p:=Vector2(70+col*80,226+row*25)
		if p.y<462:
			_draw_symbol(p,variables[i],i,12)
			_text(_cap(variables[i]),p+Vector2(17,4),8,MUTED)
	var layout := _graph_layout(puzzle.edges,Rect2(336,211,1024,230))
	for edge in puzzle.edges:
		if not layout.has(edge.from) or not layout.has(edge.to):continue
		_draw_arrow(layout[edge.from],layout[edge.to],edge.negative)
	for i in range(variables.size()):
		if layout.has(variables[i]):_draw_symbol(layout[variables[i]],variables[i],i,15)
	_text("QUESTION",Vector2(1160,460),8,VIOLET)
	_draw_symbol(Vector2(1230,455),puzzle.subject,variables.find(puzzle.subject),11)
	_text("?",Vector2(1252,462),20,WHITE)
	_draw_symbol(Vector2(1283,455),puzzle.target,variables.find(puzzle.target),11)

func _draw_controls() -> void:
	_text("REASONING HOPS",Vector2(75,507),10,VIOLET);_text("%02d"%hops,Vector2(602,508),26,WHITE)
	_text("DISTRACTORS",Vector2(805,507),10,VIOLET);_text("%02d"%distractors,Vector2(1333,508),26,WHITE)
	var hop_start:=Vector2(88,536);var hop_end:=Vector2(622,536);var hop_ratio:=float(hops-1)/11.0
	var dis_start:=Vector2(818,536);var dis_end:=Vector2(1352,536);var dis_ratio:=float(distractors)/40.0
	draw_line(hop_start,hop_end,Color(0.28,0.34,0.44,0.62),5,true);draw_line(hop_start,hop_start.lerp(hop_end,hop_ratio),VIOLET,5,true)
	draw_line(dis_start,dis_end,Color(0.28,0.34,0.44,0.62),5,true);draw_line(dis_start,dis_start.lerp(dis_end,dis_ratio),VIOLET,5,true)
	_text("01",Vector2(75,568),9,MUTED);_text("12 MAX",Vector2(593,568),9,MUTED)
	_text("00",Vector2(805,568),9,MUTED);_text("40 MAX",Vector2(1325,568),9,MUTED)
	draw_line(Vector2(720,494),Vector2(720,580),RULE,1)

func _draw_cards() -> void:
	_draw_card(Rect2(42,594,600,274),"FIG. 1.A","CANONICAL",true)
	_draw_card(Rect2(798,594,600,274),"FIG. 1.B","PERTURBED",false)
	draw_line(Vector2(720,628),Vector2(720,850),RULE,1);_center_text("Δ",Vector2(720,746),28,VIOLET)
	_center_text("PERTURB",Vector2(720,780),9,VIOLET,1.5)

func _draw_card(rect:Rect2,figure:String,label:String,canonical:bool)->void:
	draw_style_box(_panel(PANEL_2,12,RULE),rect)
	_text(figure,rect.position+Vector2(24,31),10,MUTED);_text(label,rect.position+Vector2(rect.size.x-118,31),10,VIOLET)
	draw_line(rect.position+Vector2(20,46),rect.position+Vector2(rect.size.x-20,46),RULE,1)
	_text("PREMISES",rect.position+Vector2(24,76),9,MUTED)
	_text("QUESTION",rect.position+Vector2(24,252),9,MUTED)
	_text(puzzle.question,rect.position+Vector2(100,253),14,WHITE)
	_text("TRUE" if canonical else "FALSE",rect.position+Vector2(rect.size.x-72,253),14,CYAN if canonical else VIOLET)

func _variables()->Array[String]:
	var result:Array[String]=[]
	for edge in puzzle.edges:
		if edge.from not in result:result.append(edge.from)
		if edge.to not in result:result.append(edge.to)
	return result

func _graph_layout(edges:Array,area:Rect2)->Dictionary:
	var points:={};var used:={};var cols:=15;var rows:=7
	var slots:Array[Vector2]=[]
	for row in range(rows):
		for col in range(cols):slots.append(area.position+Vector2(25+col*(area.size.x-50)/(cols-1),22+row*(area.size.y-44)/(rows-1)))
	var add:=func(name:String,preferred:Vector2=Vector2.INF):
		if points.has(name):return points[name]
		var best:=-1;var score:=INF
		for i in range(slots.size()):
			if used.has(i):continue
			var s:=slots[i].distance_to(preferred) if preferred!=Vector2.INF else float(posmod(_hash(name)+i*37,997))
			if s<score:score=s;best=i
		if best<0:best=posmod(_hash(name),slots.size())
		used[best]=true;points[name]=slots[best];return slots[best]
	for edge in edges:
		var a=points.get(edge.from);var b=points.get(edge.to);var turn=float(posmod(_hash(edge.from+edge.to),320)-160)*PI/180.0
		if a==null and b==null:
			a=add.call(edge.from,area.get_center() if points.is_empty() else Vector2.INF);add.call(edge.to,a+Vector2.from_angle(turn)*105)
		elif a!=null and b==null:add.call(edge.to,a+Vector2.from_angle(turn)*105)
		elif a==null:add.call(edge.from,b-Vector2.from_angle(turn)*105)
	return points

func _draw_arrow(a:Vector2,b:Vector2,negative:bool)->void:
	var direction:=(b-a).normalized();var start:=a+direction*18;var finish:=b-direction*18
	draw_line(start,finish,Color(0.65,0.73,0.86,0.48),1.4,true)
	draw_line(finish,finish-direction.rotated(0.55)*8,Color(0.65,0.73,0.86,0.48),1.4,true)
	draw_line(finish,finish-direction.rotated(-0.55)*8,Color(0.65,0.73,0.86,0.48),1.4,true)
	if negative:
		var mid:=(start+finish)*0.5;draw_line(mid-direction.rotated(PI/2)*6,mid+direction.rotated(PI/2)*6,VIOLET,2)

func _draw_symbol(center:Vector2,name:String,index:int,radius:float)->void:
	if index<0:index=0
	var color: Color = COLORS[posmod(index*3+name.unicode_at(0),COLORS.size())]
	var count: int = [24,4,4,3,6,12,20,4][posmod(index*5+name.length(),8)]
	var points:=PackedVector2Array()
	var rotation:=float(posmod(index,4))*PI/4
	for i in range(count):
		var angle: float = TAU*float(i)/count+rotation;points.append(center+Vector2.from_angle(angle)*radius)
	draw_colored_polygon(points,color);draw_polyline(PackedVector2Array(points+PackedVector2Array([points[0]])),Color(color.lightened(0.45),0.9),1,true)
	draw_circle(center,radius*0.22,BLACK)

func _hash(value:String)->int:
	var result:=17
	for i in range(value.length()):result=posmod(result*31+value.unicode_at(i),2147483647)
	return result

func _cap(value:String)->String:return value.left(1).to_upper()+value.substr(1)
func _panel(fill:Color,radius:int,border:Color)->StyleBoxFlat:
	var s:=StyleBoxFlat.new();s.bg_color=fill;s.border_color=border;s.set_border_width_all(1);s.set_corner_radius_all(radius);return s
func _button_style(fill:Color,border:Color)->StyleBoxFlat:return _panel(fill,10,border)
func _text(value:String,position:Vector2,font_size:int,color:Color)->void:draw_string(font,position,value,HORIZONTAL_ALIGNMENT_LEFT,-1,font_size,color)
func _center_text(value:String,center:Vector2,font_size:int,color:Color,tracking:float=0)->void:
	var width:=font.get_string_size(value,HORIZONTAL_ALIGNMENT_LEFT,-1,font_size).x+float(max(0,value.length()-1))*tracking;var x:=center.x-width*0.5
	for character in value:
		draw_string(font,Vector2(x,center.y),character,HORIZONTAL_ALIGNMENT_LEFT,-1,font_size,color);x+=font.get_string_size(character,HORIZONTAL_ALIGNMENT_LEFT,-1,font_size).x+tracking
