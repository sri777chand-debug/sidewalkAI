import React, { useCallback, useState } from 'react';
import {
  FlatList,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useFocusEffect } from '@react-navigation/native';
import { NativeStackScreenProps } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import { normalizeHazardCategory } from '../ai/aiIntegration';
import { AccessibleButton } from '../components/AccessibleButton';
import { useAppSettings } from '../context/SettingsContext';
import { RootStackParamList } from '../navigation/types';
import {
  BackendHazardRecord,
  fetchAllBackendHazards,
} from '../services/backendApiService';
import {
  clearDetectionHistory,
  loadDetectionHistory,
} from '../services/storageService';
import { Colors, Spacing, Typography } from '../theme/theme';
import { HazardDetection } from '../types/detection';

type Props = NativeStackScreenProps<RootStackParamList, 'History'>;

interface UnifiedHistoryItem {
  key: string;
  source: 'local' | 'backend';
  detection: HazardDetection;
}

function backendRecordToDetection(record: BackendHazardRecord): HazardDetection {
  return {
    id: `backend_${record.id}`,
    objectName: record.hazard_type,
    hazardCategory: normalizeHazardCategory(record.hazard_type),
    confidence: record.confidence,
    bbox: [0, 0, 0, 0],
    direction: 'CENTRE',
    proximity: 'UNKNOWN',
    warningStatus:
      record.hazard_type === 'open_manhole' ||
      record.hazard_type === 'broken_sidewalk' ||
      record.hazard_type === 'construction_barrier'
        ? 'CRITICAL'
        : 'WARNING',
    warningMessage:
      record.description ||
      `Reported ${record.hazard_type.replace(/_/g, ' ')}`,
    frameWidth: 640,
    frameHeight: 480,
    latitude: record.latitude,
    longitude: record.longitude,
    backendSyncStatus: 'synced',
    detectedAtIso: record.reported_at ?? new Date().toISOString(),
    isMockData: false,
  };
}

export const HistoryScreen: React.FC<Props> = ({ navigation }) => {
  const { fontScale } = useAppSettings();
  const [items, setItems] = useState<UnifiedHistoryItem[]>([]);
  const [syncMessage, setSyncMessage] = useState<string>(
    'Showing local history. Tap Sync to include SQLite backend reports.'
  );

  const refreshHistory = useCallback(async () => {
    const localList = await loadDetectionHistory();
    const localItems: UnifiedHistoryItem[] = localList.map((det) => ({
      key: `local_${det.id}`,
      source: 'local',
      detection: det,
    }));
    setItems(localItems);

    try {
      const backendList = await fetchAllBackendHazards();
      const backendItems: UnifiedHistoryItem[] = backendList.map((rec) => ({
        key: `backend_${rec.id}`,
        source: 'backend',
        detection: backendRecordToDetection(rec),
      }));
      const combined = [...localItems, ...backendItems].sort(
        (a, b) =>
          new Date(b.detection.detectedAtIso).getTime() -
          new Date(a.detection.detectedAtIso).getTime()
      );
      setItems(combined);
      setSyncMessage(
        `Synced ${localItems.length} local + ${backendItems.length} backend hazard(s).`
      );
    } catch {
      setSyncMessage(
        `Offline mode: showing ${localItems.length} local detection(s).`
      );
    }
  }, []);

  useFocusEffect(
    useCallback(() => {
      refreshHistory();
    }, [refreshHistory])
  );

  const handleClearLocal = async () => {
    await clearDetectionHistory();
    await refreshHistory();
  };

  return (
    <SafeAreaView style={styles.safeArea} edges={['bottom']}>
      <View style={styles.container}>
        <View style={styles.syncBanner}>
          <Text style={styles.syncText}>{syncMessage}</Text>
        </View>

        {items.length === 0 ? (
          <View style={styles.emptyCard}>
            <Ionicons name="time-outline" size={48} color={Colors.accentCyan} />
            <Text
              style={[
                styles.emptyTitle,
                { fontSize: Typography.sectionTitle * fontScale },
              ]}
            >
              No Detection History Yet
            </Text>
            <Text style={styles.emptyBody}>
              Obstacles detected on your camera or stored in the Flask SQLite
              database will appear here with timestamps.
            </Text>
          </View>
        ) : (
          <FlatList
            data={items}
            keyExtractor={(item) => item.key}
            contentContainerStyle={styles.listContent}
            renderItem={({ item }) => {
              const det = item.detection;
              const dt = new Date(det.detectedAtIso);
              const dateLabel = dt.toLocaleDateString();
              const timeLabel = dt.toLocaleTimeString();
              const confPct = Math.round(det.confidence * 100);

              return (
                <TouchableOpacity
                  accessible
                  accessibilityRole="button"
                  accessibilityLabel={`${det.objectName.replace(/_/g, ' ')}, ${det.direction}, ${det.warningStatus}, detected on ${dateLabel} at ${timeLabel}`}
                  onPress={() =>
                    navigation.navigate('DetectionResult', { detection: det })
                  }
                  style={styles.historyCard}
                >
                  <View style={styles.cardHeader}>
                    <Text
                      style={[
                        styles.hazardName,
                        { fontSize: Typography.bodyLarge * fontScale },
                      ]}
                    >
                      {det.objectName.replace(/_/g, ' ')}
                    </Text>
                    <View
                      style={[
                        styles.statusBadge,
                        det.warningStatus === 'CRITICAL'
                          ? styles.badgeCritical
                          : styles.badgeWarning,
                      ]}
                    >
                      <Text style={styles.badgeText}>{det.warningStatus}</Text>
                    </View>
                  </View>

                  <Text style={styles.metaRow}>
                    {item.source === 'backend' ? 'SQLite Backend' : 'Local Device'}{' '}
                    • Confidence: {confPct}%
                    {det.isMockData ? ' • [MOCK UI TEST]' : ''}
                  </Text>
                  {det.latitude !== undefined && det.longitude !== undefined ? (
                    <Text style={styles.timestamp}>
                      GPS: {det.latitude.toFixed(5)}, {det.longitude.toFixed(5)}
                    </Text>
                  ) : null}
                  <Text style={styles.timestamp}>
                    {dateLabel} at {timeLabel}
                  </Text>
                </TouchableOpacity>
              );
            }}
          />
        )}

        <View style={styles.footer}>
          <AccessibleButton
            title="Sync with Backend"
            iconName="refresh"
            variant="secondary"
            onPress={refreshHistory}
          />
          {items.some((i) => i.source === 'local') ? (
            <AccessibleButton
              title="Clear Local History"
              iconName="trash"
              variant="danger"
              onPress={handleClearLocal}
            />
          ) : null}
        </View>
      </View>
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: Colors.background,
  },
  container: {
    flex: 1,
    padding: Spacing.md,
    gap: Spacing.sm,
  },
  syncBanner: {
    backgroundColor: Colors.surface,
    borderColor: Colors.surfaceBorder,
    borderWidth: 1,
    borderRadius: 10,
    padding: Spacing.sm,
  },
  syncText: {
    color: Colors.textSecondary,
    fontSize: 13,
    fontWeight: '600',
  },
  listContent: {
    gap: Spacing.sm,
    paddingBottom: Spacing.md,
  },
  historyCard: {
    backgroundColor: Colors.surface,
    borderColor: Colors.surfaceBorder,
    borderWidth: 1,
    borderRadius: 14,
    padding: Spacing.md,
    gap: 6,
  },
  cardHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 8,
  },
  hazardName: {
    color: Colors.textPrimary,
    fontWeight: '800',
    textTransform: 'capitalize',
    flex: 1,
  },
  statusBadge: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 8,
    borderWidth: 1,
  },
  badgeCritical: {
    backgroundColor: Colors.criticalBg,
    borderColor: Colors.criticalBorder,
  },
  badgeWarning: {
    backgroundColor: Colors.warningBg,
    borderColor: Colors.warningBorder,
  },
  badgeText: {
    color: Colors.textPrimary,
    fontSize: 12,
    fontWeight: '800',
  },
  metaRow: {
    color: Colors.accentCyan,
    fontSize: 14,
    fontWeight: '700',
  },
  timestamp: {
    color: Colors.textSecondary,
    fontSize: 14,
  },
  emptyCard: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: Spacing.lg,
    gap: Spacing.sm,
  },
  emptyTitle: {
    color: Colors.textPrimary,
    fontWeight: '800',
    textAlign: 'center',
  },
  emptyBody: {
    color: Colors.textSecondary,
    fontSize: 16,
    textAlign: 'center',
    lineHeight: 24,
  },
  footer: {
    gap: Spacing.xs,
  },
});
