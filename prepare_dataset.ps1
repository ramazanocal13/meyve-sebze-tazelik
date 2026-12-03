param(
    [string]$SourcePath = (Join-Path $PSScriptRoot 'data'),
    [string]$OutputPath = (Join-Path $PSScriptRoot 'training_data'),
    [int]$Seed = 42
)

$ErrorActionPreference = 'Stop'

$sourceFull = [System.IO.Path]::GetFullPath($SourcePath)
$outputFull = [System.IO.Path]::GetFullPath($OutputPath)

if (-not (Test-Path -LiteralPath $sourceFull -PathType Container)) {
    throw "Kaynak klasör bulunamadı: $sourceFull"
}
if (Test-Path -LiteralPath $outputFull) {
    throw "Çıktı klasörü zaten var; üzerine yazmamak için işlem durduruldu: $outputFull"
}
$sourcePrefix = $sourceFull.TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
if ($outputFull.StartsWith($sourcePrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Çıktı klasörü kaynak data klasörünün içinde olamaz.'
}

Add-Type -TypeDefinition @'
using System;
using System.Collections.Concurrent;
using System.IO;
using System.Security.Cryptography;
using System.Threading.Tasks;

public static class DatasetFileHasher
{
    public static ConcurrentDictionary<string, string> HashFiles(string[] paths)
    {
        var result = new ConcurrentDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var options = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Math.Min(8, Environment.ProcessorCount)) };
        Parallel.ForEach(paths, options, path =>
        {
            using (var sha = SHA256.Create())
            using (var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024, FileOptions.SequentialScan))
            {
                var bytes = sha.ComputeHash(stream);
                result[path] = BitConverter.ToString(bytes).Replace("-", "").ToLowerInvariant();
            }
        });
        return result;
    }
}
'@

function Get-FreshnessLabel([string]$RelativePath) {
    $parts = $RelativePath -split '[\\/]'
    foreach ($part in $parts) {
        $name = [System.IO.Path]::GetFileNameWithoutExtension($part).Trim()
        if ($name -match '(?i)^semi[\s_-]*fresh\b') { return 'Semi_Fresh' }
    }
    foreach ($part in $parts) {
        $name = [System.IO.Path]::GetFileNameWithoutExtension($part).Trim()
        if ($name -match '(?i)^fresh$' -or $name -match '(?i)^fresh[\s_-]' -or $name -match '(?i)[\s_-]fresh$') { return 'Fresh' }
    }
    foreach ($part in $parts) {
        $name = [System.IO.Path]::GetFileNameWithoutExtension($part).Trim()
        if ($name -match '(?i)^rotten$' -or $name -match '(?i)^rotten[\s_-]' -or $name -match '(?i)[\s_-]rotten$') { return 'Rotten' }
    }
    return $null
}

$supportedExtensions = @('.jpg', '.jpeg', '.png', '.webp')
$allFiles = @(Get-ChildItem -LiteralPath $sourceFull -File -Recurse -Force)
$candidates = [System.Collections.Generic.List[object]]::new()
$excluded = [System.Collections.Generic.List[object]]::new()

foreach ($file in $allFiles) {
    $relative = $file.FullName.Substring($sourcePrefix.Length).Replace('\', '/')
    $label = Get-FreshnessLabel $relative
    $extension = $file.Extension.ToLowerInvariant()
    $reason = $null

    if (-not $label) {
        if ($relative -match '(?i)(^|/)(expired)(/|$)') {
            $reason = 'Expired etiketi var; tazelik sınıfı belirsiz.'
        } else {
            $reason = 'Klasör adı açık bir Fresh, Semi Fresh veya Rotten etiketi taşımıyor.'
        }
    } elseif ($extension -notin $supportedExtensions) {
        $reason = "Eğitim çıktısında desteklenen uzantılardan değil: $extension"
    }

    if ($reason) {
        $excluded.Add([PSCustomObject]@{
            source_file = "data/$relative"
            source_folder = (Split-Path -Parent $relative)
            reason = $reason
        })
    } else {
        $candidates.Add([PSCustomObject]@{
            SourceFullPath = $file.FullName
            SourceRelativePath = "data/$relative"
            SourceFolder = (Split-Path -Parent $relative)
            Label = $label
            Extension = $extension
            Bytes = $file.Length
        })
    }
}

if ($candidates.Count -eq 0) { throw 'Açık biçimde etiketlenmiş desteklenen görsel bulunamadı.' }
Write-Host ("Hash hesaplanıyor: {0:N0} görsel, {1:N2} GB" -f $candidates.Count, (($candidates | Measure-Object Bytes -Sum).Sum / 1GB))

$candidatePaths = [string[]]@($candidates | ForEach-Object { $_.SourceFullPath })
$hashes = [DatasetFileHasher]::HashFiles($candidatePaths)
foreach ($row in $candidates) { $row | Add-Member -NotePropertyName Sha256 -NotePropertyValue $hashes[$row.SourceFullPath] }

$duplicates = [System.Collections.Generic.List[object]]::new()
$conflicts = [System.Collections.Generic.List[object]]::new()
$unique = [System.Collections.Generic.List[object]]::new()

foreach ($group in ($candidates | Group-Object Sha256)) {
    $labelSet = @($group.Group | Select-Object -ExpandProperty Label -Unique)
    if ($labelSet.Count -gt 1) {
        foreach ($row in $group.Group) {
            $conflicts.Add([PSCustomObject]@{
                source_file = $row.SourceRelativePath
                label = $row.Label
                sha256 = $row.Sha256
                reason = 'Aynı görsel içeriği birden fazla tazelik etiketi altında bulundu.'
            })
        }
        continue
    }

    $orderedCopies = @($group.Group | Sort-Object SourceRelativePath)
    $unique.Add($orderedCopies[0])
    if ($orderedCopies.Count -gt 1) {
        foreach ($duplicate in $orderedCopies | Select-Object -Skip 1) {
            $duplicates.Add([PSCustomObject]@{
                duplicate_file = $duplicate.SourceRelativePath
                kept_file = $orderedCopies[0].SourceRelativePath
                label = $orderedCopies[0].Label
                sha256 = $duplicate.Sha256
            })
        }
    }
}

if ($unique.Count -eq 0) { throw 'Çakışan etiketler çıkarıldıktan sonra eğitim görseli kalmadı.' }
Write-Host ("Tekil ve etiketi açık görsel: {0:N0}; aynı etiketli kopyalar: {1:N0}; çakışan etiketler: {2:N0}" -f $unique.Count, $duplicates.Count, $conflicts.Count)

$null = New-Item -ItemType Directory -Path $outputFull
$classNames = @('Fresh', 'Semi_Fresh', 'Rotten')
$manifest = [System.Collections.Generic.List[object]]::new()
$classIndex = 0

foreach ($className in $classNames) {
    $classRows = @($unique | Where-Object Label -eq $className)
    if ($classRows.Count -eq 0) { $classIndex++; continue }

    $random = [System.Random]::new($Seed + $classIndex)
    for ($i = $classRows.Count - 1; $i -gt 0; $i--) {
        $j = $random.Next(0, $i + 1)
        $temp = $classRows[$i]
        $classRows[$i] = $classRows[$j]
        $classRows[$j] = $temp
    }

    $trainCount = [int][Math]::Floor($classRows.Count * 0.8)
    $validationCount = [int][Math]::Floor($classRows.Count * 0.1)
    for ($i = 0; $i -lt $classRows.Count; $i++) {
        if ($i -lt $trainCount) { $split = 'train' }
        elseif ($i -lt ($trainCount + $validationCount)) { $split = 'validation' }
        else { $split = 'test' }

        $row = $classRows[$i]
        $relativeOutput = "$split/$className/$($row.Sha256)$($row.Extension)"
        $destination = Join-Path $outputFull ($relativeOutput -replace '/', [System.IO.Path]::DirectorySeparatorChar)
        $destinationDirectory = Split-Path -Parent $destination
        if (-not (Test-Path -LiteralPath $destinationDirectory)) { $null = New-Item -ItemType Directory -Path $destinationDirectory -Force }
        [System.IO.File]::Copy($row.SourceFullPath, $destination, $false)
        $manifest.Add([PSCustomObject]@{
            source_file = $row.SourceRelativePath
            source_folder = $row.SourceFolder
            class = $className
            split = $split
            prepared_file = $relativeOutput
            sha256 = $row.Sha256
            bytes = $row.Bytes
        })
    }
    $classIndex++
}

$manifest | Sort-Object split, class, prepared_file | Export-Csv -LiteralPath (Join-Path $outputFull 'manifest.csv') -NoTypeInformation -Encoding UTF8
$excluded | Sort-Object source_file | Export-Csv -LiteralPath (Join-Path $outputFull 'excluded.csv') -NoTypeInformation -Encoding UTF8
$duplicates | Sort-Object duplicate_file | Export-Csv -LiteralPath (Join-Path $outputFull 'duplicates.csv') -NoTypeInformation -Encoding UTF8
$conflicts | Sort-Object source_file | Export-Csv -LiteralPath (Join-Path $outputFull 'label_conflicts.csv') -NoTypeInformation -Encoding UTF8

$counts = foreach ($split in @('train', 'validation', 'test')) {
    foreach ($className in $classNames) {
        $count = @($manifest | Where-Object { $_.split -eq $split -and $_.class -eq $className }).Count
        [PSCustomObject]@{ split = $split; class = $className; images = $count }
    }
}
$counts | Export-Csv -LiteralPath (Join-Path $outputFull 'class_counts.csv') -NoTypeInformation -Encoding UTF8

$readme = @"
# Eğitim verisi

Bu klasör, kaynak `data` içindeki açık tazelik etiketli görsellerden hazırlanmıştır.

## Klasör yapısı

- `train/`: sınıf başına yaklaşık %80
- `validation/`: sınıf başına yaklaşık %10
- `test/`: sınıf başına kalan görseller
- Sınıflar: `Fresh`, `Semi_Fresh`, `Rotten`

Klasörler, PyTorch `ImageFolder` benzeri araçlarla kullanılabilir. Bölme, sınıf bazında sabit tohum `$Seed` ile karıştırılarak yapıldı.

## Denetim dosyaları

- `manifest.csv`: her hazırlanan görselin kaynak yolu, sınıfı, bölmesi ve SHA-256 özeti
- `class_counts.csv`: sınıf ve bölme başına görsel sayısı
- `duplicates.csv`: aynı sınıf içindeki birebir tekrarlar; yalnızca bir kopya kullanıldı
- `label_conflicts.csv`: aynı görsel birden fazla sınıf etiketiyle bulunduğu için dışarıda bırakılanlar
- `excluded.csv`: açık sınıf etiketi olmayan veya desteklenmeyen uzantıdaki dosyalar

Görsel dosyaları kaynak veriyi korumak için kopyalandı. Yaş aralığı içeren klasör adları tek başına tazelik sınıfını kesinleştirmediğinden `excluded.csv` içinde bırakıldı.

## Yeniden üretme

Proje klasöründe PowerShell ile `.prepare_dataset.ps1` çalıştırın. Varsayılan çıktı `training_data` klasörüdür. Var olan çıktının üzerine yazılmaz.
"@
Set-Content -LiteralPath (Join-Path $outputFull 'README.md') -Value $readme -Encoding UTF8

Write-Host ("Hazırlandı: {0}" -f $outputFull)
Write-Host ("Toplam tekil görsel: {0:N0}" -f $manifest.Count)
