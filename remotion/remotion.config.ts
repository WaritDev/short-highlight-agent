import { Config } from "@remotion/cli/config";

// Preserve full alpha transparency for ProRes 4444 (.mov) and VP9 (.webm) overlay renders.
Config.setVideoImageFormat("png");
Config.setOverwriteOutput(true);
Config.setPixelFormat("yuva444p10le");
Config.setCodec("prores");
Config.setProResProfile("4444");
