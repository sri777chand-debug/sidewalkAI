import React, { useCallback, useState } from 'react';
import {
  Linking,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useFocusEffect } from '@react-navigation/native';
import { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { AccessibleButton } from '../components/AccessibleButton';
import {
  getBackendBaseUrl,
  setBackendBaseUrl,
} from '../config/apiConfig';
import { useAppSettings } from '../context/SettingsContext';
import { RootStackParamList } from '../navigation/types';
import {
  BackendHazardRecord,
  GpsCoordinates,
  fetchAllBackendHazards,
  fetchNearbyHazards,
} from '../services/backendApiService';
import { getCurrentGpsCoordinates } from '../services/locationService';
import { loadDetectionHistory } from '../services/storageService';
import { Colors, Spacing, Typography } from '../theme/theme';
import { HazardDetection, HazardDirection } from '../types/detection';

type Props = NativeStackScreenProps<RootStackParamList, 'AccessibilityMap'>;

const RADIUS_OPTIONS = [250, 500, 1000, 2500] as const;

export const AccessibilityMapScreen: React.FC<Props> = ({ navigation }) => {
  const { fontScale } = useAppSettings();
  const [history, setHistory] = useState<HazardDetection[]>([]);
  const [backendUrl, setBackendUrl] = useState('');
  const [radiusMeters, setRadiusMeters] = useState<number>(500);
  const [gpsCoords, setGpsCoords] = useState<GpsCoordinates | null>(null);
  const [backendHazards, setBackendHazards] = useState<BackendHazardRecord[]>([]);
  const [backendStatus, setBackendStatus] = useState(
    'Tap "Find Nearby Hazards" to query SQLite hazards using GPS.'
  );

  useFocusEffect(
    useCallback(() => {
      loadDetectionHistory().then(setHistory);
      getBackendBaseUrl().then(setBackendUrl);
    }, [])
  );

  const countByDirection = (dir: HazardDirection) =>
    history.filter((item) => item.direction === dir).length;

  const handleSyncNearby = async () => {
    try {
      const normalized = await setBackendBaseUrl(backendUrl);
      setBackendUrl(normalized);
      setBackendStatus('Reading device GPS coordinates...');

      const gpsResult = await getCurrentGpsCoordinates(true);
      if (gpsResult.coords) {
        setGpsCoords(gpsResult.coords);
        setBackendStatus(
          `Querying hazards within ${radiusMeters}m of ${gpsResult.coords.latitude.toFixed(
            4
          )}, ${gpsResult.coords.longitude.toFixed(4)}...`
        );
        const nearby = await fetchNearbyHazards(gpsResult.coords, radiusMeters);
        setBackendHazards(nearby);
        setBackendStatus(
          `Found ${nearby.length} nearby hazard(s) within ${radiusMeters} m.`
        );
      } else {
        setGpsCoords(null);
        setBackendStatus(
          `${gpsResult.errorMessage ?? 'GPS unavailable'}. Loading all backend hazards...`
        );
        const allItems = await fetchAllBackendHazards();
        setBackendHazards(allItems);
        setBackendStatus(
          `GPS unavailable; loaded ${allItems.length} active hazard(s) from backend.`
        );
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Connection failed';
      setBackendStatus(`Backend unreachable (${msg}). Showing local summary.`);
    }
  };

  const handleOpenWebMap = async () => {
    const normalized = await setBackendBaseUrl(backendUrl);
    Linking.openURL(`${normalized}/map`).catch(() => undefined);
  };

  return (
    <SafeAreaView style={styles.safeArea} edges={['bottom']}>
      <ScrollView contentContainerStyle={styles.container}>
        <View style={styles.infoCard}>
          <Ionicons name="map" size={34} color={Colors.accentCyan} />
          <Text
            style={[
              styles.title,
              { fontSize: Typography.sectionTitle * fontScale },
            ]}
          >
            Sidewalk Accessibility Map
          </Text>
          <Text style={styles.body}>
            Combines local directional detections with GPS-filtered nearby
            hazards stored in the Flask SQLite backend and OpenStreetMap.
          </Text>
          {gpsCoords ? (
            <Text style={styles.gpsLabel}>
              Current GPS: {gpsCoords.latitude.toFixed(5)},{' '}
              {gpsCoords.longitude.toFixed(5)}
            </Text>
          ) : null}
        </View>

        <View style={styles.sectorRow}>
          {(['LEFT', 'CENTRE', 'RIGHT'] as HazardDirection[]).map((dir) => (
            <View key={dir} style={styles.sectorCard}>
              <Text style={styles.sectorTitle}>{dir}</Text>
              <Text style={styles.sectorCount}>{countByDirection(dir)}</Text>
              <Text style={styles.sectorSub}>local hazards</Text>
            </View>
          ))}
        </View>

        {/* Configurable Flask Backend Connection + Nearby Search */}
        <View style={styles.infoCard}>
          <Text style={styles.fieldLabel}>Backend Server URL (PC LAN IP)</Text>
          <TextInput
            accessibilityLabel="Backend server URL"
            value={backendUrl}
            onChangeText={setBackendUrl}
            placeholder="http://192.168.1.7:5000"
            placeholderTextColor={Colors.textMuted}
            autoCapitalize="none"
            autoCorrect={false}
            style={styles.urlInput}
          />

          <Text style={styles.fieldLabel}>Search Radius</Text>
          <View style={styles.radiusRow}>
            {RADIUS_OPTIONS.map((r) => {
              const selected = radiusMeters === r;
              return (
                <TouchableOpacity
                  key={r}
                  accessibilityRole="button"
                  accessibilityState={{ selected }}
                  onPress={() => setRadiusMeters(r)}
                  style={[styles.radiusChip, selected && styles.radiusChipSelected]}
                >
                  <Text
                    style={[
                      styles.radiusChipText,
                      selected && styles.radiusChipTextSelected,
                    ]}
                  >
                    {r >= 1000 ? `${r / 1000}km` : `${r}m`}
                  </Text>
                </TouchableOpacity>
              );
            })}
          </View>

          <Text style={styles.statusText}>{backendStatus}</Text>

          <AccessibleButton
            title="Find Nearby Hazards (GPS)"
            iconName="navigate"
            variant="primary"
            onPress={handleSyncNearby}
          />
          <AccessibleButton
            title="Open Interactive Leaflet Map"
            iconName="globe"
            variant="outline"
            onPress={handleOpenWebMap}
          />

          {backendHazards.slice(0, 8).map((item) => (
            <View key={item.id} style={styles.backendItem}>
              <Text style={styles.backendItemTitle}>
                {item.hazard_type.replace(/_/g, ' ')} (
                {Math.round(item.confidence * 100)}%)
                {typeof item.distance_meters === 'number'
                  ? ` • ${Math.round(item.distance_meters)} m`
                  : ''}
              </Text>
              <Text style={styles.backendItemMeta}>
                GPS: {item.latitude.toFixed(5)}, {item.longitude.toFixed(5)}
              </Text>
              {item.description ? (
                <Text style={styles.backendItemDesc}>{item.description}</Text>
              ) : null}
            </View>
          ))}
        </View>

        <AccessibleButton
          large
          title="Scan Current Path"
          iconName="camera"
          variant="secondary"
          onPress={() => navigation.navigate('LiveCamera')}
        />
      </ScrollView>
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: Colors.background,
  },
  container: {
    padding: Spacing.md,
    paddingBottom: Spacing.xl,
    gap: Spacing.md,
  },
  infoCard: {
    backgroundColor: Colors.surface,
    borderColor: Colors.surfaceBorder,
    borderWidth: 1,
    borderRadius: 16,
    padding: Spacing.md,
    gap: Spacing.xs,
  },
  title: {
    color: Colors.textPrimary,
    fontWeight: '800',
  },
  body: {
    color: Colors.textSecondary,
    fontSize: 15,
    lineHeight: 22,
  },
  gpsLabel: {
    color: Colors.safeBorder,
    fontSize: 14,
    fontWeight: '700',
    marginTop: 4,
  },
  fieldLabel: {
    color: Colors.accentCyan,
    fontSize: 14,
    fontWeight: '700',
    marginTop: 4,
  },
  urlInput: {
    backgroundColor: Colors.surfaceElevated,
    borderColor: Colors.surfaceBorder,
    borderWidth: 1,
    borderRadius: 10,
    color: Colors.textPrimary,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 15,
  },
  radiusRow: {
    flexDirection: 'row',
    gap: Spacing.xs,
    marginBottom: 4,
  },
  radiusChip: {
    flex: 1,
    minHeight: 42,
    borderRadius: 10,
    backgroundColor: Colors.surfaceElevated,
    borderWidth: 1,
    borderColor: Colors.surfaceBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  radiusChipSelected: {
    backgroundColor: Colors.whiteButtonBg,
    borderColor: Colors.accentCyan,
    borderWidth: 2,
  },
  radiusChipText: {
    color: Colors.textPrimary,
    fontWeight: '700',
  },
  radiusChipTextSelected: {
    color: Colors.whiteButtonText,
    fontWeight: '800',
  },
  statusText: {
    color: Colors.textSecondary,
    fontSize: 14,
    marginBottom: 4,
  },
  backendItem: {
    backgroundColor: Colors.surfaceElevated,
    borderColor: Colors.surfaceBorder,
    borderWidth: 1,
    borderRadius: 10,
    padding: 10,
    marginTop: 4,
  },
  backendItemTitle: {
    color: Colors.textPrimary,
    fontWeight: '800',
    textTransform: 'capitalize',
  },
  backendItemMeta: {
    color: Colors.accentCyan,
    fontSize: 13,
    marginTop: 2,
  },
  backendItemDesc: {
    color: Colors.textSecondary,
    fontSize: 13,
    marginTop: 2,
  },
  sectorRow: {
    flexDirection: 'row',
    gap: Spacing.xs,
  },
  sectorCard: {
    flex: 1,
    backgroundColor: Colors.surfaceElevated,
    borderColor: Colors.accentCyan,
    borderWidth: 1,
    borderRadius: 14,
    padding: Spacing.md,
    alignItems: 'center',
  },
  sectorTitle: {
    color: Colors.accentCyan,
    fontSize: 14,
    fontWeight: '800',
    letterSpacing: 0.8,
  },
  sectorCount: {
    color: Colors.textPrimary,
    fontSize: 28,
    fontWeight: '900',
    marginVertical: 4,
  },
  sectorSub: {
    color: Colors.textMuted,
    fontSize: 12,
    textAlign: 'center',
  },
});
