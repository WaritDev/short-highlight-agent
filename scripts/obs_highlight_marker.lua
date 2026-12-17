--[[
OBS Studio Highlight Marker Hotkey Script (scripts/obs_highlight_marker.lua)

Writes timestamped highlight markers alongside the active OBS recording so the
pipeline's manual-marker mode (--markers / --markers-only) can extract exact moments:
  - Point marker:  HH:MM:SS HOTKEY_POINT
  - Range marker:  HH:MM:SS-HH:MM:SS HOTKEY_RANGE

Installation in OBS Studio:
  1. Tools -> Scripts -> "+" -> select scripts/obs_highlight_marker.lua
  2. Settings -> Hotkeys -> bind:
       - "Highlight Agent: Mark Point"
       - "Highlight Agent: Toggle Range Start/End"
]]

local obs = obslua

local hk_point_id = obs.OBS_INVALID_HOTKEY_ID
local hk_range_id = obs.OBS_INVALID_HOTKEY_ID

local is_recording = false
local is_paused = false
local rec_start_time = nil
local pause_start_time = nil
local paused_total_sec = 0
local range_start_sec = nil

local cfg_point_note = "HOTKEY_POINT"
local cfg_range_note = "HOTKEY_RANGE"
local cfg_fallback_dir = ""

local function format_hms(total_seconds)
    local sec = math.max(0, math.floor(total_seconds))
    local h = math.floor(sec / 3600)
    local m = math.floor((sec % 3600) / 60)
    local s = sec % 60
    return string.format("%02d:%02d:%02d", h, m, s)
end

local function normalize_dir(dir_path)
    if not dir_path or dir_path == "" then
        return ""
    end
    return dir_path:gsub("[/\\]+$", "")
end

local function get_active_recording_elapsed()
    if rec_start_time ~= nil then
        local now = os.time()
        local paused = paused_total_sec
        if is_paused and pause_start_time ~= nil then
            paused = paused + (now - pause_start_time)
        end
        return math.max(0, (now - rec_start_time) - paused)
    end

    -- Fallback when script is loaded/reloaded while OBS is already recording
    local output = obs.obs_frontend_get_recording_output()
    if output ~= nil then
        local frames = obs.obs_output_get_total_frames(output)
        obs.obs_output_release(output)
        local ovi = obs.obs_video_info()
        if obs.obs_get_video_info(ovi) and ovi.fps_num > 0 and ovi.fps_den > 0 then
            local fps = ovi.fps_num / ovi.fps_den
            if fps > 0 then
                return math.max(0, frames / fps)
            end
        end
    end
    return nil
end

local function resolve_marker_file_path()
    local output = obs.obs_frontend_get_recording_output()
    if output ~= nil then
        local settings = obs.obs_output_get_settings(output)
        if settings ~= nil then
            local rec_path = obs.obs_data_get_string(settings, "path")
            if not rec_path or rec_path == "" then
                rec_path = obs.obs_data_get_string(settings, "url")
            end
            obs.obs_data_release(settings)
            if rec_path and rec_path ~= "" then
                obs.obs_output_release(output)
                local stem = rec_path:match("^(.+)%.[^%.\\/]+$") or rec_path
                return stem .. "_markers.txt"
            end
        end
        obs.obs_output_release(output)
    end

    local rec_dir = obs.obs_frontend_get_current_record_output_path()
    if rec_dir and rec_dir ~= "" then
        return normalize_dir(rec_dir) .. "/obs_markers.txt"
    end

    if cfg_fallback_dir ~= "" then
        return normalize_dir(cfg_fallback_dir) .. "/obs_markers.txt"
    end
    return "obs_markers.txt"
end

local function append_marker_line(line)
    local path = resolve_marker_file_path()
    local fh, err = io.open(path, "a")
    if not fh then
        obs.script_log(obs.LOG_WARNING, "[HighlightMarker] Failed to open " .. tostring(path) .. ": " .. tostring(err))
        return false
    end
    fh:write(line .. "\n")
    fh:close()
    obs.script_log(obs.LOG_INFO, "[HighlightMarker] Wrote to " .. path .. ": " .. line)
    return true
end

local function on_hotkey_mark_point(pressed)
    if not pressed then
        return
    end
    if not obs.obs_frontend_recording_active() then
        obs.script_log(obs.LOG_WARNING, "[HighlightMarker] Ignored Mark Point: OBS is not currently recording.")
        return
    end
    local elapsed = get_active_recording_elapsed()
    if elapsed == nil then
        obs.script_log(obs.LOG_WARNING, "[HighlightMarker] Could not determine recording timestamp.")
        return
    end
    local note = (cfg_point_note ~= "" and cfg_point_note) or "HOTKEY_POINT"
    append_marker_line(format_hms(elapsed) .. " " .. note)
end

local function on_hotkey_toggle_range(pressed)
    if not pressed then
        return
    end
    if not obs.obs_frontend_recording_active() then
        obs.script_log(obs.LOG_WARNING, "[HighlightMarker] Ignored Toggle Range: OBS is not currently recording.")
        return
    end
    local elapsed = get_active_recording_elapsed()
    if elapsed == nil then
        obs.script_log(obs.LOG_WARNING, "[HighlightMarker] Could not determine recording timestamp.")
        return
    end

    if range_start_sec == nil then
        range_start_sec = elapsed
        obs.script_log(obs.LOG_INFO, "[HighlightMarker] Range START marked at " .. format_hms(range_start_sec))
    else
        local start_s = math.min(range_start_sec, elapsed)
        local end_s = math.max(range_start_sec, elapsed)
        local note = (cfg_range_note ~= "" and cfg_range_note) or "HOTKEY_RANGE"
        append_marker_line(format_hms(start_s) .. "-" .. format_hms(end_s) .. " " .. note)
        range_start_sec = nil
    end
end

local function on_frontend_event(event)
    if event == obs.OBS_FRONTEND_EVENT_RECORDING_STARTED then
        is_recording = true
        is_paused = false
        rec_start_time = os.time()
        pause_start_time = nil
        paused_total_sec = 0
        range_start_sec = nil
    elseif event == obs.OBS_FRONTEND_EVENT_RECORDING_PAUSED then
        if is_recording and not is_paused then
            is_paused = true
            pause_start_time = os.time()
        end
    elseif event == obs.OBS_FRONTEND_EVENT_RECORDING_UNPAUSED then
        if is_recording and is_paused and pause_start_time ~= nil then
            paused_total_sec = paused_total_sec + (os.time() - pause_start_time)
            pause_start_time = nil
            is_paused = false
        end
    elseif event == obs.OBS_FRONTEND_EVENT_RECORDING_STOPPED then
        if range_start_sec ~= nil then
            local elapsed = get_active_recording_elapsed()
            if elapsed ~= nil and elapsed >= range_start_sec then
                local note = (cfg_range_note ~= "" and cfg_range_note) or "HOTKEY_RANGE"
                append_marker_line(format_hms(range_start_sec) .. "-" .. format_hms(elapsed) .. " " .. note)
            end
        end
        is_recording = false
        is_paused = false
        rec_start_time = nil
        pause_start_time = nil
        paused_total_sec = 0
        range_start_sec = nil
    end
end

function script_description()
    return "<b>Viral Stream Highlight Marker</b><br>"
        .. "Hotkeys to mark Point (<code>HH:MM:SS HOTKEY_POINT</code>) and "
        .. "Range (<code>HH:MM:SS-HH:MM:SS HOTKEY_RANGE</code>) highlights into "
        .. "<code>&lt;recording&gt;_markers.txt</code> (fallback: <code>obs_markers.txt</code>)."
end

function script_properties()
    local props = obs.obs_properties_create()
    obs.obs_properties_add_text(props, "point_note", "Point Marker Note", obs.OBS_TEXT_DEFAULT)
    obs.obs_properties_add_text(props, "range_note", "Range Marker Note", obs.OBS_TEXT_DEFAULT)
    obs.obs_properties_add_path(props, "fallback_dir", "Fallback Output Folder", obs.OBS_PATH_DIRECTORY, "", nil)
    return props
end

function script_defaults(settings)
    obs.obs_data_set_default_string(settings, "point_note", "HOTKEY_POINT")
    obs.obs_data_set_default_string(settings, "range_note", "HOTKEY_RANGE")
    obs.obs_data_set_default_string(settings, "fallback_dir", "")
end

function script_update(settings)
    cfg_point_note = obs.obs_data_get_string(settings, "point_note")
    cfg_range_note = obs.obs_data_get_string(settings, "range_note")
    cfg_fallback_dir = obs.obs_data_get_string(settings, "fallback_dir")
end

function script_load(settings)
    hk_point_id = obs.obs_hotkey_register_frontend(
        "obs_highlight_mark_point",
        "Highlight Agent: Mark Point",
        on_hotkey_mark_point
    )
    local point_arr = obs.obs_data_get_array(settings, "obs_highlight_mark_point")
    if point_arr ~= nil then
        obs.obs_hotkey_load(hk_point_id, point_arr)
        obs.obs_data_array_release(point_arr)
    end

    hk_range_id = obs.obs_hotkey_register_frontend(
        "obs_highlight_toggle_range",
        "Highlight Agent: Toggle Range Start/End",
        on_hotkey_toggle_range
    )
    local range_arr = obs.obs_data_get_array(settings, "obs_highlight_toggle_range")
    if range_arr ~= nil then
        obs.obs_hotkey_load(hk_range_id, range_arr)
        obs.obs_data_array_release(range_arr)
    end

    obs.obs_frontend_add_event_callback(on_frontend_event)
end

function script_save(settings)
    local point_arr = obs.obs_hotkey_save(hk_point_id)
    obs.obs_data_set_array(settings, "obs_highlight_mark_point", point_arr)
    obs.obs_data_array_release(point_arr)

    local range_arr = obs.obs_hotkey_save(hk_range_id)
    obs.obs_data_set_array(settings, "obs_highlight_toggle_range", range_arr)
    obs.obs_data_array_release(range_arr)
end
