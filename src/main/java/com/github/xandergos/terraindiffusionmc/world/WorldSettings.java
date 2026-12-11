package com.github.xandergos.terraindiffusionmc.world;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.util.Locale;
import java.util.Properties;
import java.util.concurrent.atomic.AtomicReference;

/**
 * A world's Terrain Diffusion generation settings, chosen when the world is created and saved with it.
 *
 * <p>Every setting except {@code scale} shapes the synthetic conditioning map the coarse model follows (feature sizes,
 * ocean share, temperature, rainfall) or how strictly it follows it ({@code *Guidance}, the model's conditioning
 * signal-to-noise ratio). Defaults reproduce the model's own configuration exactly.
 *
 * @param scale               blocks per native pixel (1 to 6): horizontal and vertical world scale
 * @param continentSize       size of continents and oceans, times the model default (frequency_mult[0])
 * @param climateZoneSize     size of temperature and rainfall regions, times the model default (frequency_mult[1-4])
 * @param oceanCoverage       share of the conditioning map below sea level, 0.05 to 0.95 (drop_water_pct); the
 *                            model default is {@link #DEFAULT_OCEAN_COVERAGE}
 * @param temperatureOffset   degrees C added to the conditioning map's sea-level temperature
 * @param precipitationScale  multiplier on the conditioning map's annual precipitation
 * @param elevationGuidance   how strictly terrain follows the conditioning map's elevation, times the default
 *                            (cond_snr[0]); lower gives the model more freedom
 * @param climateGuidance     the same for the climate channels (cond_snr[1-4])
 * @param verticalExaggeration heights above sea level times this (1 to 3), at most {@link WorldScaleManager#MAX_SCALE}
 *                            / scale so the world fits Minecraft's build height; steepens every slope
 */
public record WorldSettings(int scale, float continentSize, float climateZoneSize, float oceanCoverage,
                            float temperatureOffset, float precipitationScale, float elevationGuidance,
                            float climateGuidance, float verticalExaggeration) {
    /** Ocean share of the model's shipped elevation statistics (the world map with half its water dropped). */
    public static final float DEFAULT_OCEAN_COVERAGE = 0.58f;

    public static final WorldSettings DEFAULT = new WorldSettings(WorldScaleManager.DEFAULT_SCALE, 1f, 1f,
            DEFAULT_OCEAN_COVERAGE, 0f, 1f, 1f, 1f, 1f);

    /** Without vertical exaggeration. */
    public WorldSettings(int scale, float continentSize, float climateZoneSize, float oceanCoverage,
                         float temperatureOffset, float precipitationScale, float elevationGuidance,
                         float climateGuidance) {
        this(scale, continentSize, climateZoneSize, oceanCoverage, temperatureOffset, precipitationScale,
                elevationGuidance, climateGuidance, 1f);
    }

    /** Ranges for the creation screen and for validation: {min, max, step}. */
    public enum Field {
        SCALE(1, WorldScaleManager.MAX_SCALE, 1),
        CONTINENT_SIZE(0.25f, 4f, 0.05f),
        CLIMATE_ZONE_SIZE(0.25f, 4f, 0.05f),
        OCEAN_COVERAGE(0.05f, 0.95f, 0.01f),
        TEMPERATURE_OFFSET(-20f, 20f, 0.5f),
        PRECIPITATION_SCALE(0.25f, 4f, 0.05f),
        ELEVATION_GUIDANCE(0.1f, 8f, 0.05f),
        CLIMATE_GUIDANCE(0.1f, 8f, 0.05f),
        VERTICAL_EXAGGERATION(1f, 3f, 0.25f);

        public final float min, max, step;

        Field(float min, float max, float step) {
            this.min = min;
            this.max = max;
            this.step = step;
        }

        /** Snake-case key, used in saved data, the config file and translation keys. */
        public String key() {
            return name().toLowerCase(Locale.ROOT);
        }

        public float clamp(float value) {
            if (Float.isNaN(value)) return get(DEFAULT);
            float snapped = min + Math.round((value - min) / step) * step;
            return Math.max(min, Math.min(max, snapped));
        }

        public float get(WorldSettings s) {
            return switch (this) {
                case SCALE -> s.scale;
                case CONTINENT_SIZE -> s.continentSize;
                case CLIMATE_ZONE_SIZE -> s.climateZoneSize;
                case OCEAN_COVERAGE -> s.oceanCoverage;
                case TEMPERATURE_OFFSET -> s.temperatureOffset;
                case PRECIPITATION_SCALE -> s.precipitationScale;
                case ELEVATION_GUIDANCE -> s.elevationGuidance;
                case CLIMATE_GUIDANCE -> s.climateGuidance;
                case VERTICAL_EXAGGERATION -> s.verticalExaggeration;
            };
        }

        /** Human-readable value, for sliders and logs. */
        public String format(float v) {
            return switch (this) {
                case SCALE -> String.format(Locale.ROOT, "%d (%.0f m per block)", (int) v, 30f / v);
                case OCEAN_COVERAGE -> String.format(Locale.ROOT, "%.0f%%", v * 100);
                case TEMPERATURE_OFFSET -> String.format(Locale.ROOT, "%+.1f °C", v);
                default -> String.format(Locale.ROOT, "×%.2f", v);
            };
        }
    }

    public WorldSettings {
        scale = WorldScaleManager.clampScale(scale);
        continentSize = Field.CONTINENT_SIZE.clamp(continentSize);
        climateZoneSize = Field.CLIMATE_ZONE_SIZE.clamp(climateZoneSize);
        oceanCoverage = Field.OCEAN_COVERAGE.clamp(oceanCoverage);
        temperatureOffset = Field.TEMPERATURE_OFFSET.clamp(temperatureOffset);
        precipitationScale = Field.PRECIPITATION_SCALE.clamp(precipitationScale);
        elevationGuidance = Field.ELEVATION_GUIDANCE.clamp(elevationGuidance);
        climateGuidance = Field.CLIMATE_GUIDANCE.clamp(climateGuidance);
        verticalExaggeration = Field.VERTICAL_EXAGGERATION.clamp(verticalExaggeration);
        // Vertical scale (scale x exaggeration) up to MAX_SCALE: the tallest world type fits it.
        float maxExaggeration = Field.VERTICAL_EXAGGERATION.step
                * (float) Math.floor((float) WorldScaleManager.MAX_SCALE / scale / Field.VERTICAL_EXAGGERATION.step + 1e-4);
        verticalExaggeration = Math.max(1f, Math.min(verticalExaggeration, maxExaggeration));
    }

    /** Blocks per native pixel vertically. */
    public float verticalScale() {
        return scale * verticalExaggeration;
    }

    /**
     * The world type (world height) these settings need, as a scale: terrain_diffusion_scale_N is tall enough for a
     * vertical scale up to N.
     */
    public int heightTier() {
        return WorldScaleManager.clampScale((int) Math.ceil(verticalScale() - 1e-4));
    }

    /** A copy with one field changed (clamped to its range). */
    public WorldSettings with(Field field, float value) {
        float[] v = values();
        v[field.ordinal()] = value;
        return of(v);
    }

    public WorldSettings withScale(int newScale) {
        return with(Field.SCALE, newScale);
    }

    private float[] values() {
        Field[] fields = Field.values();
        float[] v = new float[fields.length];
        for (Field f : fields) v[f.ordinal()] = f.get(this);
        return v;
    }

    private static WorldSettings of(float[] v) {
        return new WorldSettings(Math.round(v[0]), v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
    }

    /** Whether everything but the scale is at the model default (terrain identical to earlier versions). */
    public boolean isDefaultGeneration() {
        return withScale(DEFAULT.scale).equals(DEFAULT);
    }

    public String toJson() {
        JsonObject o = new JsonObject();
        for (Field f : Field.values()) {
            if (f == Field.SCALE) o.addProperty(f.key(), scale);
            else o.addProperty(f.key(), f.get(this));
        }
        return new Gson().toJson(o);
    }

    /** Parses {@link #toJson()}; missing or malformed fields take their defaults. */
    public static WorldSettings fromJson(String json) {
        float[] v = DEFAULT.values();
        if (json != null && !json.isBlank()) {
            try {
                JsonObject o = new JsonParser().parse(json).getAsJsonObject(); // not parseString: Minecraft 1.17.1 ships gson 2.8.0
                for (Field f : Field.values()) {
                    if (o.has(f.key())) v[f.ordinal()] = o.get(f.key()).getAsFloat();
                }
            } catch (RuntimeException ignored) {
                // Keep defaults for anything unreadable.
            }
        }
        return of(v);
    }

    /** Reads {@code world.<key>} entries (new-world defaults on dedicated servers). */
    public static WorldSettings fromProperties(Properties p) {
        float[] v = DEFAULT.values();
        for (Field f : Field.values()) {
            String s = p.getProperty("world." + f.key());
            if (s == null || s.isBlank()) continue;
            try {
                v[f.ordinal()] = Float.parseFloat(s.trim());
            } catch (NumberFormatException ignored) {
                // Keep the default.
            }
        }
        return of(v);
    }

    /** One line for logs and commands. */
    public String describe() {
        StringBuilder sb = new StringBuilder();
        for (Field f : Field.values()) {
            if (sb.length() > 0) sb.append(", ");
            sb.append(f.key()).append('=').append(f.format(f.get(this)));
        }
        return sb.toString();
    }

    // --- Hand-off from the world-creation screen to the (integrated) server in the same JVM ---

    private static final AtomicReference<WorldSettings> PENDING = new AtomicReference<>();

    /** Set by the world-creation screen; consumed when the new world first loads. */
    public static void setPending(WorldSettings settings) {
        PENDING.set(settings);
    }

    /** The settings the creation screen currently shows: the pending ones, else the config defaults. */
    public static WorldSettings pendingOrDefaults() {
        WorldSettings pending = PENDING.get();
        return pending != null ? pending : newWorldDefaults();
    }

    /** Forget a choice (a new creation screen was opened). */
    public static void clearPending() {
        PENDING.set(null);
    }

    /** Settings for a world being created now: the creation screen's choice, else the config defaults. */
    public static WorldSettings consumeForNewWorld() {
        WorldSettings pending = PENDING.getAndSet(null);
        return pending != null ? pending : newWorldDefaults();
    }

    private static WorldSettings newWorldDefaults() {
        return com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig.newWorldSettings();
    }
}
