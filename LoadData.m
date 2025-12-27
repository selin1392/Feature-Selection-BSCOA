function data = LoadData(NameData)


%% Load Data
data = importdata(['DataSets\',NameData,'.mat']);
if isstruct(data)
data = data.data;
end