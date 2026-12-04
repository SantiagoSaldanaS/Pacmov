# graphics_utils.py
# ----------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


import sys
import math
import random
import string
import time
import types
import tkinter
import os.path

_Windows = sys.platform == 'win32'  # True if on Win95/98/NT

_root_window = None      # The root window for graphics output
_canvas = None      # The canvas which holds graphics
_canvas_xs = None      # Size of canvas object
_canvas_ys = None
_canvas_x = None      # Current position on canvas
_canvas_y = None
_canvas_col = None      # Current colour (set to black below)
_canvas_tsize = 12
_canvas_tserifs = 0
_is_fullscreen = False
_saved_geometry = None
_show_heatmap = True
_paused = False
_manual_mode = False
_kiosk_stats = {'game': 1, 'wins': 0, 'completed': 0}


def _toggle_heatmap(event=None):
    global _show_heatmap
    _show_heatmap = not _show_heatmap
    if not _show_heatmap and _canvas is not None:
        _canvas.delete('risk_heatmap')
        _canvas.delete('decision_overlay')


def _toggle_pause(event=None):
    global _paused
    _paused = not _paused
    update_kiosk_hud()


def _toggle_manual(event=None):
    global _manual_mode
    _manual_mode = not _manual_mode
    update_kiosk_hud()


def update_kiosk_stats(game_num, wins, completed):
    _kiosk_stats['game'] = game_num
    _kiosk_stats['wins'] = wins
    _kiosk_stats['completed'] = completed
    update_kiosk_hud()


def update_kiosk_hud():
    if _canvas is None or _canvas_xs is None:
        return
    try:
        _canvas.delete('kiosk_hud')
        g = _kiosk_stats['game']
        w = _kiosk_stats['wins']
        c = _kiosk_stats['completed']
        pct = int(round((w / c) * 100)) if c > 0 else 0
        mode_txt = "PAUSA" if _paused else ("MANUAL (Flechas)" if _manual_mode else "IA MARKOV")
        mode_col = "#f59e0b" if _paused else ("#38bdf8" if _manual_mode else "#4ade80")
        font_sz = max(9, int((_canvas_ys + 1) * 0.015))
        hud_text = f"#{g} | WINS: {w}/{c} ({pct}%) | {mode_txt}   [H:Mapa  M:Jugar  Espacio:Pausa]"
        _canvas.create_text(
            _canvas_xs - 14,
            _canvas_ys - 12,
            text=hud_text,
            fill=mode_col,
            anchor='e',
            font=('Helvetica', font_sz, 'bold'),
            tags='kiosk_hud'
        )
    except Exception:
        pass


def _get_current_monitor_rect(win):
    if not _Windows:
        return (0, 0, win.winfo_screenwidth(), win.winfo_screenheight())
    try:
        import ctypes
        from ctypes import wintypes

        class RECT(ctypes.Structure):
            _fields_ = [('left', wintypes.LONG), ('top', wintypes.LONG),
                        ('right', wintypes.LONG), ('bottom', wintypes.LONG)]

        class MONITORINFO(ctypes.Structure):
            _fields_ = [('cbSize', wintypes.DWORD), ('rcMonitor', RECT),
                        ('rcWork', RECT), ('dwFlags', wintypes.DWORD)]

        user32 = ctypes.windll.user32
        hwnd = win.winfo_id()
        hmon = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor
            return (r.left, r.top, r.right - r.left, r.bottom - r.top)
    except Exception:
        pass
    return (0, 0, win.winfo_screenwidth(), win.winfo_screenheight())


def _toggle_fullscreen(event=None):
    global _is_fullscreen, _saved_geometry
    if _root_window is None:
        return
    if not _is_fullscreen:
        _saved_geometry = _root_window.geometry()
        x, y, w, h = _get_current_monitor_rect(_root_window)
        _root_window.overrideredirect(True)
        _root_window.geometry(f"{w}x{h}+{x}+{y}")
        _root_window.focus_force()
        _is_fullscreen = True
    else:
        _exit_fullscreen()


def _exit_fullscreen(event=None):
    global _is_fullscreen
    if _root_window is not None and _is_fullscreen:
        _root_window.overrideredirect(False)
        if _saved_geometry:
            _root_window.geometry(_saved_geometry)
        _is_fullscreen = False


def format_color(r, g, b):
    return '#%02x%02x%02x' % (int(r * 255), int(g * 255), int(b * 255))


def color_to_vector(color):
    return [int(x, 16) / 256.0 for x in [color[1:3], color[3:5], color[5:7]]]


if _Windows:
    _canvas_tfonts = ['times new roman', 'lucida console']
else:
    _canvas_tfonts = ['times', 'lucidasans-24']
    pass  # XXX need defaults here


def sleep(secs):
    global _root_window
    if _root_window is None:
        time.sleep(secs)
    else:
        while _paused and _root_window is not None:
            _root_window.update()
            time.sleep(0.05)
        _root_window.update_idletasks()
        if secs > 0:
            _root_window.after(int(1000 * secs), _root_window.quit)
            _root_window.mainloop()
        else:
            _root_window.update()


def begin_graphics(width=640, height=480, color=format_color(0, 0, 0), title=None):

    global _root_window, _canvas, _canvas_x, _canvas_y, _canvas_xs, _canvas_ys, _bg_color

    # Save the canvas size parameters
    _canvas_xs, _canvas_ys = width - 1, height - 1
    _canvas_x, _canvas_y = 0, _canvas_ys
    _bg_color = color

    # Reuse existing window in kiosk mode so it stays on the same monitor & fullscreen state
    if _root_window is not None and _canvas is not None:
        try:
            _root_window.title(title or 'Pacmov — Expo Ingeniería (F11 Fullscreen)')
            _root_window.configure(bg=color)
            _canvas.config(width=width, height=height, bg=color, highlightthickness=0)
            clear_screen()
            _canvas.update()
            _clear_keys()
            return
        except Exception:
            _root_window = None
            _canvas = None

    # Create the root window
    _root_window = tkinter.Tk()
    _root_window.protocol('WM_DELETE_WINDOW', _destroy_window)
    _root_window.title(title or 'Pacmov — Expo Ingeniería (F11 Fullscreen)')
    _root_window.configure(bg=color)
    _root_window.resizable(True, True)

    # Create the canvas object
    try:
        _canvas = tkinter.Canvas(_root_window, width=width, height=height, bg=color, highlightthickness=0)
        _canvas.pack(expand=True)
        draw_background()
        _canvas.update()
    except:
        _root_window = None
        raise

    # Bind to key-down and key-up events
    _root_window.bind("<F11>", _toggle_fullscreen)
    _root_window.bind("<Escape>", _exit_fullscreen)
    _root_window.bind("<h>", _toggle_heatmap)
    _root_window.bind("<H>", _toggle_heatmap)
    _root_window.bind("<space>", _toggle_pause)
    _root_window.bind("<m>", _toggle_manual)
    _root_window.bind("<M>", _toggle_manual)
    _root_window.bind("<KeyPress>", _keypress)
    _root_window.bind("<KeyRelease>", _keyrelease)
    _root_window.bind("<FocusIn>", _clear_keys)
    _root_window.bind("<FocusOut>", _clear_keys)
    _root_window.bind("<Button-1>", _leftclick)
    _root_window.bind("<Button-2>", _rightclick)
    _root_window.bind("<Button-3>", _rightclick)
    _root_window.bind("<Control-Button-1>", _ctrl_leftclick)
    _clear_keys()


_leftclick_loc = None
_rightclick_loc = None
_ctrl_leftclick_loc = None


def _leftclick(event):
    global _leftclick_loc
    _leftclick_loc = (event.x, event.y)


def _rightclick(event):
    global _rightclick_loc
    _rightclick_loc = (event.x, event.y)


def _ctrl_leftclick(event):
    global _ctrl_leftclick_loc
    _ctrl_leftclick_loc = (event.x, event.y)


def wait_for_click():
    while True:
        global _leftclick_loc
        global _rightclick_loc
        global _ctrl_leftclick_loc
        if _leftclick_loc is not None:
            val = _leftclick_loc
            _leftclick_loc = None
            return val, 'left'
        if _rightclick_loc is not None:
            val = _rightclick_loc
            _rightclick_loc = None
            return val, 'right'
        if _ctrl_leftclick_loc is not None:
            val = _ctrl_leftclick_loc
            _ctrl_leftclick_loc = None
            return val, 'ctrl_left'
        sleep(0.05)


def draw_background():
    corners = [(0, 0), (0, _canvas_ys), (_canvas_xs, _canvas_ys), (_canvas_xs, 0)]
    bg = polygon(corners, _bg_color, fill_color=_bg_color, filled=True, smoothed=False)
    if _canvas is not None:
        _canvas.addtag_withtag('bg_rect', bg)


def draw_risk_heatmap(cells, grid_width, grid_height, decision_cells=None):
    """Draw Markov risk/hunt heatmap cells and Pacman decision indicators."""
    if _canvas is None or _canvas_xs is None:
        return
    try:
        _canvas.delete('risk_heatmap')
        _canvas.delete('decision_overlay')
        grid_size = (_canvas_xs + 1) / float(grid_width + 1)
        half = grid_size * 0.5
        if _show_heatmap:
            for (gx, gy, color) in cells:
                cx = (gx + 1) * grid_size
                cy = (grid_height - gy) * grid_size
                _canvas.create_rectangle(
                    cx - half, cy - half, cx + half, cy + half,
                    fill=color, outline='', tags='risk_heatmap'
                )
            if _canvas.find_withtag('bg_rect'):
                _canvas.tag_lower('risk_heatmap')
                _canvas.tag_raise('risk_heatmap', 'bg_rect')
            if decision_cells:
                pad = grid_size * 0.42
                for (gx, gy, is_best) in decision_cells:
                    cx = (gx + 1) * grid_size
                    cy = (grid_height - gy) * grid_size
                    if is_best:
                        _canvas.create_rectangle(
                            cx - pad, cy - pad, cx + pad, cy + pad,
                            outline='#22c55e', width=2, fill='',
                            tags='decision_overlay'
                        )
                    else:
                        _canvas.create_rectangle(
                            cx - pad * 0.65, cy - pad * 0.65, cx + pad * 0.65, cy + pad * 0.65,
                            outline='#475569', width=1, fill='',
                            tags='decision_overlay'
                        )
                if _canvas.find_withtag('bg_rect'):
                    _canvas.tag_lower('decision_overlay')
                    _canvas.tag_raise('decision_overlay', 'bg_rect')
        update_kiosk_hud()
    except Exception:
        pass


def _destroy_window(event=None):
    sys.exit(0)
#    global _root_window
#    _root_window.destroy()
#    _root_window = None
    # print "DESTROY"


def end_graphics():
    global _mouse_enabled
    try:
        sleep(1)
    except SystemExit as e:
        print('Ending graphics raised an exception:', e)
    finally:
        _mouse_enabled = 0
        _clear_keys()


def clear_screen(background=None):
    global _canvas_x, _canvas_y
    _canvas.delete('all')
    draw_background()
    _canvas_x, _canvas_y = 0, _canvas_ys


def polygon(coords, outline_color, fill_color=None, filled=1, smoothed=1, behind=0, width=1):
    c = []
    for coord in coords:
        c.append(coord[0])
        c.append(coord[1])
    if fill_color is None:
        fill_color = outline_color
    if filled == 0:
        fill_color = ""
    poly = _canvas.create_polygon(c, outline=outline_color, fill=fill_color, smooth=smoothed, width=width)
    if behind > 0:
        _canvas.tag_lower(poly, behind)  # Higher should be more visible
    return poly


def square(pos, r, color, filled=1, behind=0):
    x, y = pos
    coords = [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)]
    return polygon(coords, color, color, filled, 0, behind=behind)


def circle(pos, r, outline_color, fill_color, endpoints=None, style='pieslice', width=2):
    x, y = pos
    x0, x1 = x - r - 1, x + r
    y0, y1 = y - r - 1, y + r
    if endpoints is None:
        e = [0, 359]
    else:
        e = list(endpoints)
    while e[0] > e[1]:
        e[1] = e[1] + 360

    return _canvas.create_arc(x0, y0, x1, y1, outline=outline_color, fill=fill_color,
                              extent=e[1] - e[0], start=e[0], style=style, width=width)


def image(pos, file="../../blueghost.gif"):
    x, y = pos
    # img = PhotoImage(file=file)
    return _canvas.create_image(x, y, image=tkinter.PhotoImage(file=file), anchor=tkinter.NW)


def refresh():
    _canvas.update_idletasks()


def move_circle(identifier, pos, r, endpoints=None):
    global _canvas_x, _canvas_y

    x, y = pos
#    x0, x1 = x - r, x + r + 1
#    y0, y1 = y - r, y + r + 1
    x0, x1 = x - r - 1, x + r
    y0, y1 = y - r - 1, y + r
    if endpoints is None:
        e = [0, 359]
    else:
        e = list(endpoints)
    while e[0] > e[1]:
        e[1] = e[1] + 360

    if os.path.isfile('flag'):
        edit(identifier, ('extent', e[1] - e[0]))
    else:
        edit(identifier, ('start', e[0]), ('extent', e[1] - e[0]))
    move_to(identifier, x0, y0)


def edit(identifier, *args):
    _canvas.itemconfigure(identifier, **dict(args))


def text(pos, color, contents, font='Helvetica', size=12, style='normal', anchor="nw"):
    global _canvas_x, _canvas_y
    x, y = pos
    font = (font, str(size), style)
    return _canvas.create_text(x, y, fill=color, text=contents, font=font, anchor=anchor)


def change_text(identifier, new_text, font=None, size=12, style='normal'):
    _canvas.itemconfigure(identifier, text=new_text)
    if font is not None:
        _canvas.itemconfigure(identifier, font=(font, '-%d' % size, style))


def change_color(identifier, new_color):
    _canvas.itemconfigure(identifier, fill=new_color)


def line(here, there, color=format_color(0, 0, 0), width=2):
    x0, y0 = here[0], here[1]
    x1, y1 = there[0], there[1]
    return _canvas.create_line(x0, y0, x1, y1, fill=color, width=width)

##############################################################################
### Keypress handling ########################################################
##############################################################################

# We bind to key-down and key-up events.


_keysdown = {}
_keyswaiting = {}
# This holds an unprocessed key release.  We delay key releases by up to
# one call to keys_pressed() to get round a problem with auto repeat.
_got_release = None


def _keypress(event):
    global _got_release
    # remap_arrows(event)
    _keysdown[event.keysym] = 1
    _keyswaiting[event.keysym] = 1
#    print event.char, event.keycode
    _got_release = None


def _keyrelease(event):
    global _got_release
    # remap_arrows(event)
    try:
        del _keysdown[event.keysym]
    except:
        pass
    _got_release = 1


def remap_arrows(event):
    # TURN ARROW PRESSES INTO LETTERS (SHOULD BE IN KEYBOARD AGENT)
    if event.char in ['a', 's', 'd', 'w']:
        return
    if event.keycode in [37, 101]:  # LEFT ARROW (win / x)
        event.char = 'a'
    if event.keycode in [38, 99]:  # UP ARROW
        event.char = 'w'
    if event.keycode in [39, 102]:  # RIGHT ARROW
        event.char = 'd'
    if event.keycode in [40, 104]:  # DOWN ARROW
        event.char = 's'


def _clear_keys(event=None):
    global _keysdown, _got_release, _keyswaiting
    _keysdown = {}
    _keyswaiting = {}
    _got_release = None


def keys_pressed(d_o_e=lambda arg: _root_window.dooneevent(arg),
                 d_w=tkinter._tkinter.DONT_WAIT):
    d_o_e(d_w)
    if _got_release:
        d_o_e(d_w)
    return list(_keysdown.keys())


def keys_waiting():
    global _keyswaiting
    keys = list(_keyswaiting.keys())
    _keyswaiting = {}
    return keys

# Block for a list of keys...


def wait_for_keys():
    keys = []
    while not keys:
        keys = keys_pressed()
        sleep(0.05)
    return keys


def remove_from_screen(x,
                       d_o_e=lambda arg: _root_window.dooneevent(arg),
                       d_w=tkinter._tkinter.DONT_WAIT):
    _canvas.delete(x)
    d_o_e(d_w)


def _adjust_coords(coord_list, x, y):
    for i in range(0, len(coord_list), 2):
        coord_list[i] = coord_list[i] + x
        coord_list[i + 1] = coord_list[i + 1] + y
    return coord_list


def move_to(current_object, x, y=None,
            d_o_e=lambda arg: _root_window.dooneevent(arg),
            d_w=tkinter._tkinter.DONT_WAIT):
    if y is None:
        try:
            x, y = x
        except:
            raise Exception('incomprehensible coordinates')

    horiz = True
    new_coords = []
    current_x, current_y = _canvas.coords(current_object)[0:2]  # first point
    for coord in _canvas.coords(current_object):
        if horiz:
            inc = x - current_x
        else:
            inc = y - current_y
        horiz = not horiz

        new_coords.append(coord + inc)

    _canvas.coords(current_object, *new_coords)
    d_o_e(d_w)


def move_by(current_object, x, y=None,
            d_o_e=lambda arg: _root_window.dooneevent(arg),
            d_w=tkinter._tkinter.DONT_WAIT, lift=False):
    if y is None:
        try:
            x, y = x
        except:
            raise Exception('incomprehensible coordinates')

    horiz = True
    new_coords = []
    for coord in _canvas.coords(current_object):
        if horiz:
            inc = x
        else:
            inc = y
        horiz = not horiz

        new_coords.append(coord + inc)

    _canvas.coords(current_object, *new_coords)
    d_o_e(d_w)
    if lift:
        _canvas.tag_raise(current_object)


def write_postscript(filename):
    """Writes the current canvas to a postscript file."""
    with open(filename, 'w') as ps_file:
        ps_file.write(_canvas.postscript(pageanchor='sw', y='0.c', x='0.c'))

ghost_shape = [
    (0, - 0.5),
    (0.25, - 0.75),
    (0.5, - 0.5),
    (0.75, - 0.75),
    (0.75, 0.5),
    (0.5, 0.75),
    (- 0.5, 0.75),
    (- 0.75, 0.5),
    (- 0.75, - 0.75),
    (- 0.5, - 0.5),
    (- 0.25, - 0.75)
]

if __name__ == '__main__':
    begin_graphics()
    clear_screen()
    ghost_shape = [(x * 10 + 20, y * 10 + 20) for x, y in ghost_shape]
    g = polygon(ghost_shape, format_color(1, 1, 1))
    move_to(g, (50, 50))
    circle((150, 150), 20, format_color(0.7, 0.3, 0.0), endpoints=[15, - 15])
    sleep(2)
